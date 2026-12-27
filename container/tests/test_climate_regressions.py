"""Climate executor regressions for service selection, readouts and weather discovery."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.climate_executor import execute_climate_action
from app.entity.visibility import EntityVisibilityRepository
from tests.helpers import attach_expect_state_shim, make_entity_index_entry, make_entity_state


@pytest.fixture
def ha(mock_ha_rest_client, monkeypatch, approval_disabled):
    monkeypatch.setattr("app.agents.action_executor._settings_float", AsyncMock(return_value=0.01))
    mock_ha_rest_client.call_service.return_value = []
    return attach_expect_state_shim(mock_ha_rest_client)


@pytest.mark.parametrize(
    ("entity_id", "action", "parameters", "service", "payload", "observed"),
    [
        ("fan.desk", "set_fan_mode", {"fan_mode": " Off "}, "turn_off", {}, "off"),
        ("fan.desk", "set_fan_mode", {"fan_mode": "ON"}, "turn_on", {}, "on"),
        ("fan.desk", "fan_oscillate", {"oscillating": False}, "oscillate", {"oscillating": False}, "on"),
        ("fan.desk", "set_fan_direction", {"direction": "reverse"}, "set_direction", {"direction": "reverse"}, "on"),
        ("humidifier.hall", "set_humidifier_mode", {"mode": "eco", "humidity": 60}, "set_mode", {"mode": "eco"}, "on"),
    ],
)
async def test_executed_command_matches_device_service(ha, entity_id, action, parameters, service, payload, observed):
    ha.get_state.side_effect = [{"state": "on" if observed == "off" else "off"}, {"state": observed}]
    result = await execute_climate_action(
        {"action": action, "entity_id": entity_id, "parameters": parameters}, ha, None, None
    )

    domain = entity_id.split(".")[0]
    ha.call_service.assert_awaited_once_with(domain, service, entity_id, payload or None)
    assert result["success"] and result["new_state"] == observed
    assert result["executed_command"] == {
        "domain": domain,
        "service": service,
        "entity_id": entity_id,
        "service_data": payload,
    }


@pytest.mark.parametrize(("delta", "low", "high"), [("2.2", 21, 25), (-3.4, 17, 20.5)])
async def test_relative_change_shifts_both_targets_within_device_limits(ha, delta, low, high):
    ha.get_state.return_value = {
        "state": "heat_cool",
        "attributes": {
            "temperature": float("nan"),
            "target_temp_low": 19,
            "target_temp_high": 24,
            "target_temp_step": 0.5,
            "min_temp": 17,
            "max_temp": 25,
        },
    }
    action = {"action": "set_temperature", "entity_id": "climate.hall", "parameters": {"temperature_delta": delta}}
    result = await execute_climate_action(action, ha, None, None)

    ha.call_service.assert_awaited_once_with(
        "climate", "set_temperature", "climate.hall", {"target_temp_low": low, "target_temp_high": high}
    )
    assert result["success"]
    assert result["cacheable"] is False


@pytest.mark.parametrize(
    ("action", "parameters", "reason"),
    [
        ("set_fan_mode", {"fan_mode": " "}, "Which fan mode"),
        ("set_fan_mode", {"fan_mode": "turbo"}, "does not support"),
        ("set_fan_percentage", {"percentage": "fast"}, "could not understand"),
    ],
)
async def test_unusable_fan_setting_preserves_state_without_a_write(ha, action, parameters, reason):
    ha.get_state.return_value = {"state": "on", "attributes": {"preset_modes": ["normal"]}}
    result = await execute_climate_action(
        {"action": action, "entity_id": "fan.desk", "parameters": parameters}, ha, None, None
    )

    assert not result["success"] and not result["cacheable"]
    assert result["new_state"] == "on"
    assert reason in result["speech"]
    ha.call_service.assert_not_awaited()


@pytest.mark.parametrize(
    ("entity_id", "attrs", "readings"),
    [
        (
            "fan.desk",
            {"percentage": 0, "preset_mode": "sleep", "oscillating": False, "direction": "reverse"},
            ["speed 0%", "preset sleep", "not oscillating", "direction reverse"],
        ),
        (
            "humidifier.hall",
            {"humidity": 55, "current_humidity": 37, "mode": "eco"},
            ["target humidity 55%", "current humidity 37%", "mode eco"],
        ),
        ("climate.hall", {"target_temp_low": 19, "target_temp_high": 22}, ["range 19-22"]),
        (
            "weather.home",
            {"wind_bearing": 0, "visibility": 12, "visibility_unit": "km"},
            ["wind bearing 0", "visibility 12 km"],
        ),
    ],
)
async def test_reports_device_readings_including_false_and_zero(ha, entity_id, attrs, readings):
    action = "query_weather" if entity_id.startswith("weather.") else "query_climate_state"
    ha.get_state.return_value = make_entity_state(entity_id, "Home", attributes=attrs)
    result = await execute_climate_action({"action": action, "entity_id": entity_id}, ha, None, None)

    assert result["success"] and not result["cacheable"]
    assert all(reading in result["speech"] for reading in readings)
    ha.call_service.assert_not_awaited()


async def test_listing_applies_agent_visibility_to_fans_and_humidifiers(ha, monkeypatch):
    ha.get_states.return_value = [
        make_entity_state("fan.desk", "Desk", state="on", attributes={"percentage": 40}),
        make_entity_state("humidifier.hall", "Hall", state="on", attributes={"humidity": 55}),
        make_entity_state("fan.hidden", "Private", state="on", attributes={"percentage": 75}),
    ]
    entries = {
        state["entity_id"]: make_entity_index_entry(
            state["entity_id"],
            state["attributes"]["friendly_name"],
            area="bedroom" if state["entity_id"] == "fan.hidden" else "office",
        )
        for state in ha.get_states.return_value
    }
    rules = [{"rule_type": "area_exclude", "rule_value": "bedroom"}]
    monkeypatch.setattr(EntityVisibilityRepository, "get_rules", AsyncMock(return_value=rules))
    index = SimpleNamespace(get_by_id=entries.get)
    result = await execute_climate_action({"action": "list_climate"}, ha, index, None, agent_id="climate-agent")

    assert result["success"]
    assert "Desk: on, speed 40%" in result["speech"]
    assert "Hall: on, target 55%" in result["speech"]
    assert "Private" not in result["speech"] and "75%" not in result["speech"]


@pytest.mark.parametrize(
    ("action", "entity_id"), [("query_climate_state", "fan.desk"), ("query_weather", "weather.home")]
)
@pytest.mark.parametrize("response", [None, TimeoutError()])
async def test_missing_or_unreachable_state_is_not_cacheable(ha, action, entity_id, response):
    ha.get_state.side_effect = [response]
    result = await execute_climate_action({"action": action, "entity_id": entity_id}, ha, None, None)

    assert not result["success"] and not result["cacheable"]
    assert result["entity_id"] == entity_id and result["new_state"] is None
    assert result["metadata"]["top_entity_id"] == entity_id


@pytest.mark.parametrize("action", ["list_climate", "query_weather", "query_weather_forecast"])
async def test_unavailable_state_listing_never_picks_a_target(ha, action):
    ha.get_states.side_effect = TimeoutError()
    result = await execute_climate_action({"action": action}, ha, None, None)

    assert not result["success"] and not result["entity_id"]
    ha.get_state.assert_not_awaited()
    ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("failure", ["index", "visibility"])
async def test_weather_discovery_fails_closed_on_index_or_visibility_error(ha, monkeypatch, failure):
    entries = [make_entity_index_entry("weather.home", "Home")]
    index = SimpleNamespace(list_entries=Mock(return_value=entries))
    if failure == "index":
        index.list_entries.side_effect = RuntimeError("index unavailable")
    else:
        monkeypatch.setattr(EntityVisibilityRepository, "get_rules", AsyncMock(side_effect=TimeoutError()))

    result = await execute_climate_action({"action": "query_weather_forecast"}, ha, index, None)
    assert not result["success"] and not result["cacheable"]
    ha.get_states.assert_not_awaited()
    ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("action", ["query_weather", "query_weather_forecast"])
async def test_weather_rejects_a_direct_fan_id_before_contacting_the_device(ha, action):
    ha.get_states.return_value = [make_entity_state("fan.desk", state="on")]
    result = await execute_climate_action({"action": action, "entity_id": "fan.desk"}, ha, None, None)

    ha.get_state.assert_not_awaited()
    ha.call_service.assert_not_awaited()
    assert not result["success"] and result["entity_id"] is None


async def test_forecast_filters_undated_rows_before_speech_and_display(ha):
    ha.call_service.return_value = {
        "weather.home": [
            {"condition": "sunny"},
            {"datetime": "2026-03-02T10:00:00Z", "condition": "rainy", "temperature": 8},
        ]
    }
    action = {"action": "query_weather_forecast", "entity_id": "weather.home", "parameters": {"date": "2026-03-02"}}
    result = await execute_climate_action(action, ha, None, None)

    ha.call_service.assert_awaited_once_with(
        "weather", "get_forecasts", "weather.home", {"type": "daily"}, return_response=True
    )
    assert result["success"] and not result["cacheable"]
    assert "rainy" in result["speech"] and "sunny" not in result["speech"]
    assert [row["condition"] for row in result["visual_response"]["periods"]] == ["rainy"]


async def test_forecast_rejects_compact_calendar_dates_before_fetch(ha):
    action = {"action": "query_weather_forecast", "entity_id": "weather.home", "parameters": {"date": "20260302"}}
    result = await execute_climate_action(action, ha, None, None)

    assert not result["success"] and "date" in result["speech"]
    ha.call_service.assert_not_awaited()
    ha.get_state.assert_not_awaited()


async def test_forecast_service_and_state_fallback_both_unavailable(ha):
    ha.call_service.side_effect = TimeoutError()
    ha.get_state.side_effect = TimeoutError()
    action = {"action": "query_weather_forecast", "entity_id": "weather.home"}
    result = await execute_climate_action(action, ha, None, None)

    assert not result["success"] and not result["cacheable"]
    assert "visual_response" not in result
    ha.get_state.assert_awaited_once_with("weather.home")


async def test_unresolved_history_never_fetches_unscoped_data(ha):
    action = {"action": "query_entity_history", "entity": "missing sensor"}
    result = await execute_climate_action(action, ha, None, None)

    assert not result["success"] and not result["cacheable"]
    assert "visible entity" in result["speech"]
    ha.get_history_period.assert_not_awaited()
