"""One reminder per uninterrupted ring with real registry parsing and visibility checks."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import timer_escalation as escalation
from app.entity import visibility
from app.ha_client.rest import HARestClient
from app.ha_client.websocket import parse_entity_registry_rows
from app.models.satellite_profile import SatelliteProfile, TimerEscalation

_SENSOR = "binary_sensor.renamed"
_SOURCE = "assist_satellite.kitchen"
_TARGET = "assist_satellite.hall"
_START = "2026-12-22T11:00:00+00:00"
_NEXT = "2026-12-22T11:01:00+00:00"


def _event(old="off", new="on", stamp=_START, sensor=_SENSOR):
    return {
        "data": {
            "entity_id": sensor,
            "old_state": {"state": old} if old else None,
            "new_state": {"state": new, "last_changed": stamp} if new else None,
        }
    }


@pytest.fixture
async def home(monkeypatch):
    client = HARestClient()
    rows = [
        {"entity_id": _SOURCE, "device_id": "kitchen"},
        {"entity_id": _TARGET, "device_id": "hall"},
        {
            "entity_id": _SENSOR,
            "device_id": "kitchen",
            "platform": "esphome",
            "unique_id": "AA:BB:CC:DD:EE:FF/0/binary_sensor/Timer ringing",
        },
    ]
    assert client.timer_ringing_device_hint(_SENSOR) is None
    client._load_entity_registry = AsyncMock(side_effect=lambda: parse_entity_registry_rows(rows))
    await client.get_entity_registry()
    assert client.timer_ringing_device_hint(_SENSOR) == "kitchen"
    states = {
        _SOURCE: {"state": "idle"},
        _TARGET: {"state": "idle", "attributes": {"supported_features": 1}},
        _SENSOR: {"state": "on", "last_changed": _START},
    }
    client.get_state = AsyncMock(side_effect=states.get)
    client.call_service = AsyncMock(return_value=[])
    index = SimpleNamespace(
        get_by_id=Mock(side_effect=AssertionError),
        get_by_id_async=AsyncMock(side_effect=lambda eid: SimpleNamespace(entity_id=eid, friendly_name=eid)),
    )
    rules = visibility._VisibilityRules(domain_include={"assist_satellite"}, entity_include={_SENSOR})
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    profile = SatelliteProfile(timer_escalation=TimerEscalation(target_device_id="hall"))
    get = AsyncMock(return_value=profile)
    monkeypatch.setattr(escalation.SatelliteProfileRepository, "get", get)
    notification = {"tts_enabled": True}
    monkeypatch.setattr(
        escalation.background_actions, "_load_notification_profile", AsyncMock(return_value=notification)
    )
    monkeypatch.setattr(escalation.background_actions, "_resolve_notification_language", AsyncMock(return_value="en"))
    directory = SimpleNamespace(lookup=lambda _: SimpleNamespace(name="Kitchen Show"))
    monkeypatch.setattr(escalation, "get_device_directory", lambda: directory)
    clock = Mock(wraps=asyncio)
    clock.sleep = AsyncMock()
    monkeypatch.setattr(escalation, "asyncio", clock)
    monitor = escalation.TimerEscalationMonitor(client, index)
    yield SimpleNamespace(
        monitor=monitor,
        client=client,
        rows=rows,
        get=get,
        states=states,
        rules=rules,
        notification=notification,
        sleep=clock.sleep,
    )
    await monitor.stop()


async def _run(home, event):
    home.monitor.on_state_changed(event)
    await asyncio.gather(*home.monitor._pending.values())


async def test_single_announcement_per_ringing_interval(home):
    home.monitor.on_state_changed(_event())
    await _run(home, _event())
    await _run(home, _event(old="on"))
    await _run(home, _event())
    home.sleep.assert_awaited_once_with(30)
    home.client.call_service.assert_awaited_once_with(
        "assist_satellite", "announce", _TARGET, {"message": "Kitchen Show. A timer is still ringing."}
    )
    home.monitor.on_state_changed(_event(old="on", new="off"))
    home.states[_SENSOR]["last_changed"] = _NEXT
    await _run(home, _event(stamp=_NEXT))
    assert home.client.call_service.await_count == 2


@pytest.mark.parametrize("new", ["off", "unavailable", "unknown", None])
async def test_sensor_stops_or_disappears_during_delay(home, new):
    gate = asyncio.Event()

    async def hold(delay):
        gate.set()
        await asyncio.Event().wait()

    home.sleep.side_effect = hold
    home.monitor.on_state_changed(_event())
    await asyncio.wait_for(gate.wait(), 1)
    pending = home.monitor._pending[_SENSOR]
    home.monitor.on_state_changed(_event(old="on", new=new))
    await asyncio.gather(pending, return_exceptions=True)
    assert pending.cancelled()
    home.client.call_service.assert_not_awaited()


@pytest.mark.parametrize(
    "event",
    [
        _event(old=None),
        _event(old="unavailable"),
        _event(old="on"),
        _event(stamp=None),
        _event(sensor="binary_sensor.door"),
    ],
)
async def test_first_snapshots_and_unrelated_events_do_no_io(home, event):
    await _run(home, event)
    home.get.assert_not_awaited()
    home.client.get_state.assert_not_awaited()
    home.client.call_service.assert_not_awaited()


@pytest.mark.parametrize("target", [None, "kitchen"])
async def test_disabled_or_self_target_never_schedules_a_reminder(home, target):
    home.get.return_value = SatelliteProfile(
        timer_escalation=TimerEscalation(target_device_id=target) if target else None
    )
    await _run(home, _event())
    home.sleep.assert_not_awaited()
    home.client.get_state.assert_not_awaited()
    home.client.call_service.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    ["off", "restarted", "hidden", "wrong_device", "denied", "unsupported", "busy", "offline", "disabled", "muted"],
)
async def test_recheck_before_announcing(home, change):
    def update(_delay):
        if change == "off":
            home.states[_SENSOR]["state"] = "off"
        elif change == "restarted":
            home.states[_SENSOR]["last_changed"] = _NEXT
        elif change in {"hidden", "wrong_device"}:
            if change == "hidden":
                home.rows[1]["hidden_by"] = "user"
            else:
                home.rows[2]["device_id"] = "hall"
            home.client.clear_area_registry_cache()
        elif change == "denied":
            home.rules.entity_include.clear()
        elif change == "unsupported":
            home.states[_TARGET]["attributes"]["supported_features"] = 2
        elif change == "busy":
            home.states[_TARGET]["state"] = "listening"
        elif change == "offline":
            home.states[_TARGET]["state"] = "unavailable"
        elif change == "disabled":
            home.get.return_value = SatelliteProfile()
        elif change == "muted":
            home.notification["tts_enabled"] = False

    home.sleep.side_effect = update
    await _run(home, _event())
    home.sleep.assert_awaited_once()
    home.client.call_service.assert_not_awaited()


async def test_changed_delay_does_not_redirect_an_existing_reminder(home):
    config = TimerEscalation(target_device_id="hall", delay_seconds=45)
    home.get.side_effect = [SatelliteProfile(timer_escalation=config), home.get.return_value]
    await _run(home, _event())
    home.sleep.assert_awaited_once_with(45)
    home.client.call_service.assert_not_awaited()


async def test_new_ring_can_replace_a_cancelled_wait(home):
    started = asyncio.Event()

    async def hold_first(_delay):
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()

    home.sleep.side_effect = hold_first
    home.monitor.on_state_changed(_event())
    await asyncio.wait_for(started.wait(), 1)
    home.monitor.on_state_changed(_event(old="on", new="off"))
    home.states[_SENSOR]["last_changed"] = _NEXT
    await _run(home, _event(stamp=_NEXT))
    assert home.sleep.await_count == 2
    home.client.call_service.assert_awaited_once()


async def test_lost_announcement_response_never_retries_or_redirects(home):
    home.client.call_service.side_effect = TimeoutError
    await _run(home, _event())
    await _run(home, _event())
    home.client.call_service.assert_awaited_once()


async def test_shutdown_disarms_events_and_cancels_pending_reminder(home):
    home.monitor.on_state_changed(_event())
    await home.monitor.stop()
    home.monitor.on_state_changed(_event(stamp=_NEXT))
    assert not home.monitor._pending
    home.client.call_service.assert_not_awaited()
