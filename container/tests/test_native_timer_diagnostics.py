"""Per-device native timer snapshots use the same registry and visibility as voice control."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.timer_executor._diagnostics import native_timer_diagnostics
from app.entity import visibility
from app.ha_client.websocket import parse_entity_registry_rows

_SAT = "assist_satellite.show"
_LIST = "timer_list.countdowns"
_SENSOR = "binary_sensor.rings"
_BUTTON = "button.silence"
_DEVICE = "show"


@pytest.fixture
def show(monkeypatch):
    rules = visibility._VisibilityRules(
        domain_include={"assist_satellite", "timer_list"}, entity_include={_SENSOR, _BUTTON}
    )
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    index = SimpleNamespace(
        get_by_id=Mock(side_effect=AssertionError),
        get_by_id_async=AsyncMock(side_effect=lambda eid: SimpleNamespace(entity_id=eid, friendly_name="Satellite")),
    )
    rows = [
        {"entity_id": _SAT, "device_id": _DEVICE},
        {"entity_id": _LIST, "device_id": _DEVICE},
        {"entity_id": "timer_list.show", "device_id": "other"},
        {
            "entity_id": _SENSOR,
            "device_id": _DEVICE,
            "platform": "esphome",
            "unique_id": "AA:BB:CC:DD:EE:FF/0/binary_sensor/Timer ringing",
        },
        {
            "entity_id": _BUTTON,
            "device_id": _DEVICE,
            "platform": "esphome",
            "unique_id": "AA:BB:CC:DD:EE:FF/0/button/Stop ringing",
        },
    ]
    states = {
        _SAT: {"state": "idle"},
        _LIST: {"state": "0", "attributes": {"supported_features": 3}},
        _SENSOR: {"state": "off"},
        _BUTTON: {"state": "unknown"},
    }
    client = SimpleNamespace(
        get_entity_registry=AsyncMock(side_effect=lambda: parse_entity_registry_rows(rows)),
        get_state=AsyncMock(side_effect=states.__getitem__),
        call_service=AsyncMock(return_value={_LIST: {"timers": []}}),
    )
    return SimpleNamespace(rows=rows, states=states, client=client, index=index, rules=rules)


async def test_reports_only_visible_local_active_and_paused_timers(show):
    show.states[_SENSOR]["state"] = "on"
    timer = {"timer_id": "private", "status": "active", "name": "Tea", "remaining": 12.3, "created_duration": 60.0}
    show.client.call_service.return_value = {
        _LIST: {"timers": [timer, dict(timer, timer_id="second", name=None, status="paused"), {"status": "finished"}]}
    }
    result = await native_timer_diagnostics(show.client, show.index, _DEVICE)
    assert result == {
        "device_id": _DEVICE,
        "satellite": {"entity_id": _SAT, "status": "ready"},
        "timer_list": {"entity_id": _LIST, "status": "ready"},
        "ringing_sensor": {"entity_id": _SENSOR, "status": "ready"},
        "stop_button": {"entity_id": _BUTTON, "status": "ready"},
        "can_create": True,
        "can_stop": True,
        "ringing": True,
        "timers": [
            {"status": "active", "name": "Tea", "remaining": 13, "created_duration": 60},
            {"status": "paused", "name": None, "remaining": 13, "created_duration": 60},
        ],
    }
    show.client.get_entity_registry.assert_awaited_once()
    assert show.client.get_state.await_count == 4
    show.client.call_service.assert_awaited_once_with(
        "timer_list", "get_timers", entity_id=_LIST, service_data={"status": ["active", "paused"]}, return_response=True
    )


@pytest.mark.parametrize("reason", ["stale", "visibility_error", "no_index"])
async def test_untrusted_or_unverifiable_registry_is_a_service_failure(show, reason):
    if reason == "stale":
        show.client.cached_entities_for_device = Mock(return_value=None)
    elif reason == "visibility_error":
        show.index.get_by_id_async.side_effect = RuntimeError("Not ready")
    else:
        show.index = None
    with pytest.raises(RuntimeError):
        await native_timer_diagnostics(show.client, show.index, _DEVICE)
    show.client.get_state.assert_not_awaited()
    show.client.call_service.assert_not_awaited()


@pytest.mark.parametrize("reason", ["denied", "missing", "duplicate", "unknown_device"])
async def test_no_probes_on_unauthorized_or_untrusted_device(show, reason):
    device = _DEVICE
    if reason == "denied":
        show.rules.domain_exclude.add("assist_satellite")
    elif reason == "missing":
        show.rows[0]["disabled_by"] = "user"
    elif reason == "duplicate":
        show.rows.append({"entity_id": "assist_satellite.second", "device_id": _DEVICE})
    else:
        device = "other"
    assert await native_timer_diagnostics(show.client, show.index, device) is None
    show.client.get_state.assert_not_awaited()
    show.client.call_service.assert_not_awaited()


async def test_missing_permissions_expose_neither_ids_nor_state(show):
    show.rules.entity_include.clear()
    show.rules.domain_include.remove("timer_list")
    result = await native_timer_diagnostics(show.client, show.index, _DEVICE)
    for key in ("timer_list", "ringing_sensor", "stop_button"):
        assert result[key] == {"entity_id": None, "status": "not_visible"}
    assert not result["can_create"] and not result["can_stop"]
    assert result["ringing"] is result["timers"] is None
    show.client.get_state.assert_awaited_once_with(_SAT)
    show.client.call_service.assert_not_awaited()


@pytest.mark.parametrize("reason", ["ambiguous", "missing", "unavailable"])
async def test_unusable_list_leaves_ringing_support_intact(show, reason):
    if reason == "ambiguous":
        show.rows.append({"entity_id": "timer_list.second", "device_id": _DEVICE})
    elif reason == "missing":
        show.rows[1]["hidden_by"] = "user"
    else:
        show.states[_LIST]["state"] = "unavailable"
    result = await native_timer_diagnostics(show.client, show.index, _DEVICE)
    assert result["timer_list"] == {"entity_id": _LIST if reason == "unavailable" else None, "status": reason}
    assert not result["can_create"] and result["timers"] is None
    assert result["can_stop"] and result["ringing"] is False
    show.client.call_service.assert_not_awaited()


async def test_read_only_list_and_independent_control_failures(show):
    show.states[_LIST]["attributes"]["supported_features"] = 2
    show.states[_SENSOR]["state"] = "unknown"
    del show.states[_BUTTON]
    result = await native_timer_diagnostics(show.client, show.index, _DEVICE)
    assert result["timer_list"]["status"] == "read_only"
    assert not result["can_create"] and result["timers"] == []
    assert result["ringing_sensor"]["status"] == "unavailable"
    assert result["stop_button"]["status"] == "error"
    assert not result["can_stop"] and result["ringing"] is None


async def test_offline_satellite_disables_capabilities(show):
    show.states[_SAT]["state"] = "unavailable"
    result = await native_timer_diagnostics(show.client, show.index, _DEVICE)
    assert result["satellite"]["status"] == "unavailable"
    assert not result["can_create"] and not result["can_stop"]
    assert result["ringing"] is result["timers"] is None
    show.client.call_service.assert_not_awaited()


@pytest.mark.parametrize("response", [TimeoutError(), {_LIST: {"timers": [None]}}, {"timer_list.show": {"timers": []}}])
async def test_failed_or_malformed_timer_read_is_not_an_empty_list(show, response):
    show.client.call_service.side_effect = [response]
    result = await native_timer_diagnostics(show.client, show.index, _DEVICE)
    assert result["timers"] is None
    assert result["can_stop"] and result["can_create"]
    show.client.call_service.assert_awaited_once()
