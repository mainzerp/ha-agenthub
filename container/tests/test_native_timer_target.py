"""Exact registry ownership and visibility boundaries for satellite timers."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app.agents.action_executor import parse_actions
from app.agents.timer_executor import _helpers, execute_timer_action
from app.agents.timer_executor._native_target import resolve_timer_list, stop_ringing
from app.entity import visibility
from app.ha_client.rest import HARestClient, allow_internal_ha_service_calls
from app.ha_client.websocket import parse_entity_registry_rows

_SAT = "assist_satellite.kitchen"
_LIST = "timer_list.renamed"
_BUTTON = "button.renamed_button"
_SENSOR = "binary_sensor.renamed_sensor"
_MAC = "AA:BB:CC:DD:EE:FF"


@pytest.fixture()
def device(monkeypatch):
    rules = visibility._VisibilityRules(domain_include={"assist_satellite", "timer_list"})
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    rows = [
        {"entity_id": _SAT, "device_id": "here", "platform": "esphome"},
        {"entity_id": _LIST, "device_id": "here"},
        {"entity_id": "timer_list.kitchen", "device_id": "other"},
        {
            "entity_id": _BUTTON,
            "device_id": "here",
            "platform": "esphome",
            "unique_id": f"{_MAC}/0/button/Stop ringing",
        },
        {
            "entity_id": _SENSOR,
            "device_id": "here",
            "platform": "esphome",
            "unique_id": f"{_MAC}/0/binary_sensor/Timer ringing",
        },
    ]
    states = {_SAT: "idle", _LIST: "0", _BUTTON: "unknown", _SENSOR: "on"}
    index = SimpleNamespace(
        get_by_id=Mock(side_effect=AssertionError),
        get_by_id_async=AsyncMock(side_effect=lambda eid: SimpleNamespace(entity_id=eid, friendly_name="Kitchen")),
    )
    client = SimpleNamespace(
        get_entity_registry=AsyncMock(side_effect=lambda: parse_entity_registry_rows(rows)),
        get_state=AsyncMock(side_effect=lambda eid: {"entity_id": eid, "state": states.get(eid)}),
        call_service=AsyncMock(side_effect=lambda *_: states.update({_SENSOR: "off"})),
    )
    return SimpleNamespace(rows=rows, states=states, client=client, index=index, rules=rules)


@pytest.mark.parametrize("lost_response", [False, True])
async def test_parsed_countdown_through_registry_cache_and_rest(device, monkeypatch, lost_response):
    scheduler = AsyncMock()
    monkeypatch.setattr(_helpers, "_get_scheduler", lambda: scheduler)
    client = HARestClient()
    monkeypatch.setattr(client, "_load_entity_registry", device.client.get_entity_registry)
    writes = []

    def reply(request):
        if request.method == "GET":
            eid = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"entity_id": eid, "state": device.states[eid], "attributes": {}})
        writes.append((request.url.path, json.loads(request.content)))
        if lost_response:
            raise httpx.ReadTimeout("Timer response lost")
        return httpx.Response(200, json={"changed_states": [], "service_response": {_LIST: {"timer_id": "issued"}}})

    action = parse_actions('{"action":"start_timer","entity":"Tea","parameters":{"duration":"00:05:00"}}')[0]
    async with httpx.AsyncClient(base_url="http://ha.test", transport=httpx.MockTransport(reply)) as http:
        client._client = http
        with allow_internal_ha_service_calls("timer-agent"):
            result = await execute_timer_action(
                action, client, device.index, None, agent_id="timer-agent", device_id="here"
            )
    assert result["success"] is not lost_response
    assert writes == [("/api/services/timer_list/create_timer", {"entity_id": _LIST, "name": "Tea", "duration": 300})]
    scheduler.schedule.assert_not_awaited()


async def test_specific_list_grant_must_match_the_linked_id(device):
    device.rules.domain_exclude.add("timer_list")
    device.rules.entity_include.add("timer_list.kitchen")
    assert await resolve_timer_list(device.client, device.index, "here") is None
    device.client.get_state.assert_not_awaited()
    device.rules.entity_include.add(_LIST)
    assert await resolve_timer_list(device.client, device.index, "here") == _LIST


async def test_last_good_registry_is_insufficient_after_a_failed_refresh(device):
    device.client.cached_entities_for_device = Mock(return_value=None)
    assert await resolve_timer_list(device.client, device.index, "here") is None
    device.client.get_state.assert_not_awaited()


@pytest.mark.parametrize("features, expected", [(0, None), (2, None), (3, _LIST), (True, None), (None, None)])
async def test_create_requires_feature_bit_when_advertised(device, features, expected):
    device.client.get_state.side_effect = lambda eid: {
        "state": device.states[eid],
        "attributes": {"supported_features": features},
    }
    assert await resolve_timer_list(device.client, device.index, "here", require_create=True) == expected
    assert await resolve_timer_list(device.client, device.index, "here") == _LIST


async def test_exact_device_list_including_zero_timers(device):
    assert await resolve_timer_list(device.client, device.index, "here") == _LIST
    assert await resolve_timer_list(device.client, device.index, "other") is None
    assert await resolve_timer_list(device.client, device.index, "") is None
    assert {call.args[0] for call in device.client.get_state.await_args_list} == {_LIST, _SAT}


@pytest.mark.parametrize("entity_id", [_SAT, _LIST])
@pytest.mark.parametrize(
    "condition", ["hidden", "disabled", "denied", "duplicate", "unknown", "unavailable", "missing"]
)
async def test_no_list_without_unique_accessible_satellite_and_list(device, entity_id, condition):
    row = next(row for row in device.rows if row["entity_id"] == entity_id)
    if condition in {"hidden", "disabled"}:
        row[f"{condition}_by"] = "user"
    elif condition == "denied":
        device.rules.domain_include.remove(entity_id.partition(".")[0])
    elif condition == "duplicate":
        device.rows.append({**row, "entity_id": entity_id + "_2"})
    elif condition == "missing":
        device.index.get_by_id_async.side_effect = lambda _: None
    else:
        device.states[entity_id] = condition
    assert await resolve_timer_list(device.client, device.index, "here") is None
    if condition not in {"unknown", "unavailable"}:
        device.client.get_state.assert_not_awaited()


@pytest.mark.parametrize(
    ("button_uid", "sensor_uid"),
    [
        ("-button-stop_ringing", "-binary_sensor-timer_ringing"),
        ("-button-Stop ringing", "-binary_sensor-Timer ringing"),
        ("/0/button/Stop ringing", "/0/binary_sensor/Timer ringing"),
    ],
)
async def test_stop_only_the_ringing_device_using_its_dedicated_button(device, button_uid, sensor_uid):
    device.rules.entity_include.update({_BUTTON, _SENSOR})
    device.rows[3]["unique_id"] = _MAC + button_uid
    device.rows[4]["unique_id"] = _MAC + sensor_uid
    device.rows.append({**device.rows[3], "entity_id": "button.stop_ringing", "unique_id": f"{_MAC}/0/button/Restart"})
    result = await stop_ringing(device.client, device.index, "here")
    assert result["success"] and not result["cacheable"]
    device.client.call_service.assert_awaited_once_with("button", "press", _BUTTON, None)


@pytest.mark.parametrize("entity_id", [_BUTTON, _SENSOR])
@pytest.mark.parametrize(
    "condition", ["denied", "hidden", "other", "duplicate", "unavailable", "invalid_uid", "platform"]
)
async def test_no_press_for_invalid_or_inaccessible_controls(device, entity_id, condition):
    device.rules.entity_include.update({_BUTTON, _SENSOR})
    row = next(row for row in device.rows if row["entity_id"] == entity_id)
    if condition == "denied":
        device.rules.entity_include.remove(entity_id)
    elif condition == "hidden":
        row["hidden_by"] = "user"
    elif condition == "other":
        row["device_id"] = "other"
    elif condition == "duplicate":
        device.rows.append({**row, "entity_id": entity_id + "_2"})
    elif condition == "invalid_uid":
        row["unique_id"] += " now"
    elif condition == "platform":
        row["platform"] = "template"
    else:
        device.states[entity_id] = condition
    result = await stop_ringing(device.client, device.index, "here")
    assert not result["success"] and not result["cacheable"]
    device.client.call_service.assert_not_awaited()


async def test_wait_for_sensor_confirmation_even_when_the_button_response_is_immediate(device):
    @asynccontextmanager
    async def expect_state(entity_id, *, expected):
        assert (entity_id, expected) == (_SENSOR, "off")
        device.client.call_service.assert_not_awaited()
        observed = {}
        yield observed
        device.client.call_service.assert_awaited_once()
        observed["new_state"] = "off"

    device.client.expect_state = expect_state
    device.client.call_service.side_effect = None
    device.rules.entity_include.update({_BUTTON, _SENSOR})
    result = await stop_ringing(device.client, device.index, "here")
    assert result["success"] and not result["cacheable"]


@pytest.mark.parametrize("state", ["off", "unknown", None])
async def test_no_button_press_without_active_ringing(device, state):
    device.rules.entity_include.update({_BUTTON, _SENSOR})
    device.states[_SENSOR] = state
    result = await stop_ringing(device.client, device.index, "here")
    assert not result["success"] and not result["cacheable"]
    device.client.call_service.assert_not_awaited()


@pytest.mark.parametrize("side_effect", [TimeoutError, None])
async def test_no_retry_or_success_without_confirmation(device, side_effect):
    device.rules.entity_include.update({_BUTTON, _SENSOR})
    device.client.call_service.side_effect = side_effect
    result = await stop_ringing(device.client, device.index, "here")
    assert not result["success"] and not result["cacheable"]
    device.client.call_service.assert_awaited_once_with("button", "press", _BUTTON, None)
