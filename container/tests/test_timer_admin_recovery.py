"""Timer administration must reject invalid edits and tolerate missing HA metadata."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from app.api.routes.admin import _timers as timers
from app.ha_client.home_context import home_context_provider


@pytest.fixture
def state(monkeypatch):
    state = SimpleNamespace(timer_scheduler=AsyncMock(), ha_client=AsyncMock())
    state.ha_client.get_states.return_value = []
    state.ha_client.get_area_registry.return_value = {}
    monkeypatch.setattr(timers, "resolve_home_zone", AsyncMock(return_value=None))
    return state


@pytest.fixture
async def client(state):
    app = FastAPI()
    app.include_router(timers.router)
    app.state = state
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as session:
        yield session


@pytest.fixture
def alarm(monkeypatch):
    row = {"id": "ring", "kind": "alarm", "state": "pending", "fires_at": 1704067200}
    monkeypatch.setattr(timers.ScheduledTimersRepository, "get", AsyncMock(return_value=row))
    return row


_DAILY = {"is_recurring": True, "recurrence": {"freq": "daily"}}


@pytest.mark.parametrize(
    ("saved", "expected_zone", "anchor"),
    [
        ("invalid", "Europe/Berlin", "01:00:00"),
        ("[]", "Europe/Berlin", "01:00:00"),
        ("null", "Europe/Berlin", "01:00:00"),
        ('{"timezone":"Not/AZone"}', "UTC", "00:00:00"),
        ('{"timezone":"UTC","recurrence":{"timezone":"America/New_York"}}', "America/New_York", "19:00:00"),
    ],
)
async def test_alarm_patch_preserves_wall_clock_in_the_selected_zone(
    client, state, alarm, monkeypatch, saved, expected_zone, anchor
):
    alarm["payload_json"] = saved
    monkeypatch.setattr(home_context_provider, "get", AsyncMock(return_value=SimpleNamespace(timezone="Europe/Berlin")))

    # Simulate a host outside UTC even when the runner uses UTC.
    class HostClock(datetime):
        @classmethod
        def fromtimestamp(cls, timestamp, tz=None):
            return datetime.fromtimestamp(timestamp, tz or timers.ZoneInfo("Asia/Tokyo"))

    monkeypatch.setattr(timers, "datetime", HostClock)
    response = await client.patch("/timers/ring", json=_DAILY)
    assert response.status_code == 200
    assert state.timer_scheduler.reschedule.await_args.kwargs["recurrence"] == {
        "freq": "daily",
        "interval": 1,
        "anchor_time": anchor,
        "timezone": expected_zone,
    }


@pytest.mark.parametrize(
    "data",
    [
        {"logical_name": " "},
        {"fires_at": 0},
        {"duration_seconds": -1},
        {"is_recurring": True},
        {"recurrence": {"freq": "weekly", "byweekday": None}},
        {"recurrence": {"freq": "weekly", "byweekday": ["day"]}},
        {"recurrence": {"freq": "yearly"}},
        {"recurrence": {"freq": "daily", "interval": 0}},
    ],
)
async def test_invalid_timer_edits_never_reach_scheduler(client, state, alarm, data):
    assert (await client.patch("/timers/ring", json=data)).status_code == 422
    state.timer_scheduler.reschedule.assert_not_awaited()


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "plain", "logical_name": "  "},
        {"kind": "unknown"},
        {"kind": "plain", "duration_seconds": 0},
        {"kind": "alarm", "fires_at": 0},
    ],
)
async def test_invalid_timer_creations_never_reach_scheduler(client, state, data):
    assert (await client.post("/timers", json={"logical_name": "tea", **data})).status_code == 422
    state.timer_scheduler.schedule.assert_not_awaited()


async def test_dashboard_writes_report_unavailable_scheduler(client, state):
    state.timer_scheduler = None
    data = {"logical_name": "tea", "kind": "plain", "duration_seconds": 30, "origin_area": None}
    assert (await client.post("/timers", json=data)).status_code == 503
    assert (await client.patch("/timers/ring", json={"logical_name": "new"})).status_code == 503
    assert (await client.delete("/timers/ring")).status_code == 503


async def test_edit_rechecks_timer_state_and_rejects_alarm_options_for_plain_timers(client, state, alarm):
    alarm.update(kind="plain", state="fired")
    assert (await client.patch("/timers/ring", json={"duration_seconds": 60})).status_code == 404
    alarm["state"] = "pending"
    assert (await client.patch("/timers/ring", json={"briefing": True})).status_code == 422
    state.timer_scheduler.reschedule.assert_not_awaited()
    state.timer_scheduler.reschedule.return_value = False
    assert (await client.patch("/timers/ring", json={"duration_seconds": 60})).status_code == 404
    state.timer_scheduler.reschedule.assert_awaited_once()


async def test_recurring_alarm_needs_a_timestamp_and_recovers_without_ha_zone(client, state, alarm, monkeypatch):
    monkeypatch.setattr(home_context_provider, "get", AsyncMock(side_effect=OSError))
    alarm["fires_at"] = None
    assert (await client.patch("/timers/ring", json=_DAILY)).status_code == 422
    stamp = int(datetime(2099, 1, 1, 9, 15, tzinfo=UTC).timestamp())
    data = {"is_recurring": True, "recurrence": {"freq": "DAILY", "byweekday": ["MO"]}, "fires_at": stamp}
    assert (await client.patch("/timers/ring", json=data)).status_code == 200
    kwargs = state.timer_scheduler.reschedule.await_args.kwargs
    assert kwargs["new_fires_at"] == stamp
    assert kwargs["recurrence"] == {"freq": "daily", "interval": 1, "anchor_time": "09:15:00", "timezone": "UTC"}


async def test_dashboard_retains_local_alarms_and_history_during_ha_outage(client, state):
    state.ha_client.get_area_registry.side_effect = OSError
    state.ha_client.get_states.side_effect = OSError
    state.timer_scheduler.list.return_value = [
        {"id": str(i), "kind": "alarm", "origin_area": "kitchen", "payload_json": raw}
        for i, raw in enumerate(["{", "[]", '{"recurrence":{"freq":"weekly"}}'])
    ]
    alarms = (await client.get("/timers")).json()["alarms"]
    assert len(alarms) == 3
    assert all(not a["is_recurring"] and a["origin_label"] == "kitchen" for a in alarms)
    state.timer_scheduler.history.return_value = [{"id": "one", "origin_area": "office"}]
    assert (await client.get("/timers/history")).json()["history"][0]["origin_label"] == "office"
    state.timer_scheduler.history.side_effect = RuntimeError("internal detail")
    failure = await client.get("/timers/history")
    assert failure.status_code == 500
    assert failure.json() == {"detail": "Failed to load timer history"}


async def test_timer_origins_require_device_association_even_during_index_outage(client, state, monkeypatch):
    state.entity_index = AsyncMock()
    state.entity_index.list_entries_async.side_effect = OSError
    state.ha_client = SimpleNamespace(get_states=AsyncMock(return_value=None), render_template=AsyncMock())
    monkeypatch.setattr(timers, "entity_is_visible", AsyncMock(return_value=True))
    path = "/timers/satellites"
    assert (await client.get(path)).json() == {"satellites": []}
    state.ha_client.get_states.return_value = [{"entity_id": "assist_satellite.den"}]
    assert (await client.get(path)).json() == {"satellites": []}
    state.ha_client.render_template.assert_not_awaited()
    state.entity_index.list_entries_async.side_effect = None
    state.entity_index.list_entries_async.return_value = [SimpleNamespace(entity_id="assist_satellite.den", area="den")]
    for value in ("None", ""):
        state.ha_client.render_template.return_value = value
        assert (await client.get(path)).json() == {"satellites": []}
    state.ha_client = None
    assert (await client.get(path)).json() == {"satellites": []}
