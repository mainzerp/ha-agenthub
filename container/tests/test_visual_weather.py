"""Visual forecast facts stay optional and independent of the spoken result."""

import json
from types import MappingProxyType
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agents import climate_executor
from app.models.visual import WeatherForecast, parse_visual_response

ENTITY = "weather.home"
PERIOD = {"datetime": "2026-12-22T09:00:00+01:00", "condition": "sunny", "temperature": 21, "templow": 8}
PAYLOAD = {"kind": "weather_forecast", "entity_id": ENTITY, "forecast_type": "daily", "periods": [PERIOD]}


def test_forecast_contract_is_immutable_and_round_trips_as_json():
    card = parse_visual_response(PAYLOAD)
    assert isinstance(card, WeatherForecast)
    assert isinstance(card.periods, tuple)
    assert parse_visual_response(card) == card
    assert parse_visual_response(MappingProxyType(PAYLOAD)) == card
    assert parse_visual_response(json.loads(card.model_dump_json())) == card
    with pytest.raises(ValidationError):
        card.entity_id = "weather.other"
    with pytest.raises(ValidationError):
        card.periods[0].temperature = 0


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "weather_forecast",
        {},
        {**PAYLOAD, "device_id": "other"},
        {**PAYLOAD, "entity_id": "light.home"},
        {**PAYLOAD, "entity_id": "weather.home/other"},
        {**PAYLOAD, "forecast_type": "unsupported"},
        {**PAYLOAD, "periods": []},
        {**PAYLOAD, "periods": [PERIOD] * 8},
        {**PAYLOAD, "periods": [{**PERIOD, "action": "turn_on"}]},
        {**PAYLOAD, "temperature_unit": "{{ template }}"},
    ],
)
def test_invalid_visual_response_is_ignored(invalid):
    assert parse_visual_response(invalid) is None


@pytest.fixture
def weather(monkeypatch):
    monkeypatch.setattr(climate_executor, "_resolve_weather_entity", AsyncMock(return_value=(ENTITY, "Home", None)))
    return AsyncMock()


async def _query(ha, forecast_type="daily"):
    return await climate_executor.execute_climate_action(
        {"action": "query_weather_forecast", "parameters": {"type": forecast_type}}, ha, None, None, "climate-agent"
    )


async def test_service_forecast_reuses_only_reported_facts_and_preserves_speech(weather):
    rows = [{**PERIOD, "device_id": "untrusted", "extra": "<html>"}]
    weather.call_service.return_value = {ENTITY: {"forecast": rows}}
    result = await _query(weather)
    assert result == {
        "success": True,
        "entity_id": ENTITY,
        "new_state": None,
        "speech": "Home forecast: 2026-12-22: sunny, high 21, low 8.",
        "cacheable": False,
        "metadata": {},
        "visual_response": PAYLOAD,
    }
    weather.call_service.assert_awaited_once_with(
        "weather", "get_forecasts", ENTITY, {"type": "daily"}, return_response=True
    )
    weather.get_state.assert_not_awaited()


async def test_state_fallback_preserves_units_and_daytime_without_extra_reads(weather):
    rows = [{**PERIOD, "is_daytime": False, "precipitation": 1.5, "wind_speed": 3}]
    units = {"temperature_unit": "°F", "wind_speed_unit": "mi/h", "precipitation_unit": "in"}
    weather.call_service.return_value = {}
    weather.get_state.return_value = {"attributes": {"forecast": rows, **units}}
    result = await _query(weather, "twice_daily")
    assert result["visual_response"] == {**PAYLOAD, "periods": rows, "forecast_type": "twice_daily", **units}
    weather.call_service.assert_awaited_once()
    weather.get_state.assert_awaited_once_with(ENTITY)


async def test_hourly_forecast_uses_the_same_rolling_window_as_speech(weather):
    rows = [{**PERIOD, "datetime": f"2026-12-22T{hour:02d}:00:00Z"} for hour in range(24)]
    weather.call_service.return_value = {ENTITY: rows}
    result = await _query(weather, "hourly")
    assert result["speech"].count("sunny") == 7
    assert result["visual_response"] == {**PAYLOAD, "periods": rows[:7], "forecast_type": "hourly"}
    weather.get_state.assert_not_awaited()


@pytest.mark.parametrize(
    "bad",
    [
        {"condition": "<html>"},
        {"datetime": "2026-02-31"},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": "21"},
        {"temperature": True},
        {"is_daytime": 1},
    ],
)
async def test_bad_card_fields_preserve_successful_speech_without_state_request(weather, bad):
    rows = [{**PERIOD, **bad}]
    weather.call_service.return_value = {"forecast": rows}
    result = await _query(weather)
    assert result["success"] and not result["cacheable"]
    assert result["speech"] == "Home forecast: " + climate_executor._format_weather_forecast(rows)
    assert "visual_response" not in result
    weather.get_state.assert_not_awaited()


@pytest.mark.parametrize("fallback", [False, True])
async def test_sunday_followup_selects_only_the_requested_local_day_before_mediation(weather, fallback):
    from app.agents.actionable import ClimateAgent
    from app.models.agent import TaskContext

    context = TaskContext(local_time="2026-12-24 11:12:50", timezone="Europe/Berlin", topic_continuation=True)
    assert "2026-12-27 (Sunday)" in ClimateAgent._build_time_location_context(context)
    sunday = {**PERIOD, "datetime": "2026-12-26T23:00:00Z", "temperature": 7.9, "templow": 1.6}
    rows = [
        {**PERIOD, "datetime": "2026-12-24", "temperature": 10.2},
        {**PERIOD, "datetime": "invalid"},
        sunday,
        {**PERIOD, "datetime": "2026-12-27T23:00:00Z"},
    ]
    weather.call_service.return_value = {} if fallback else {ENTITY: {"forecast": rows}}
    weather.get_state.return_value = {"attributes": {"forecast": rows}}
    action = {"action": "query_weather_forecast", "parameters": {"type": "daily", "date": "2026-12-27"}}
    result = await climate_executor.execute_climate_action(
        action, weather, None, None, "climate-agent", task_context=context
    )
    assert result["success"] and not result["cacheable"]
    assert result["speech"] == "Home forecast (Sunday): 2026-12-27: sunny, high 7.9, low 1.6."
    assert result["visual_response"]["periods"] == [{**sunday, "datetime": "2026-12-27T00:00:00+01:00"}]
    assert sunday["datetime"] == "2026-12-26T23:00:00Z"
    weather.call_service.assert_awaited_once_with(
        "weather", "get_forecasts", ENTITY, {"type": "daily"}, return_response=True
    )
    assert weather.get_state.await_count == int(fallback)


@pytest.mark.parametrize("requested", ["2026-12-27", "2026-02-31", "Sunday", None])
async def test_unavailable_or_invalid_date_never_substitutes_first_period(weather, requested):
    weather.call_service.return_value = {ENTITY: [PERIOD]}
    action = {"action": "query_weather_forecast", "parameters": {"date": requested}}
    result = await climate_executor.execute_climate_action(action, weather, None, None, "climate-agent")
    assert not result["success"] and not result["cacheable"]
    assert "sunny" not in result["speech"] and "visual_response" not in result
    weather.get_state.assert_not_awaited()


async def test_missing_forecast_stays_a_speech_only_error(weather):
    weather.call_service.return_value = {}
    weather.get_state.return_value = None
    result = await _query(weather)
    assert not result["success"]
    assert result["speech"] == "Forecast data not available."
    assert "visual_response" not in result
