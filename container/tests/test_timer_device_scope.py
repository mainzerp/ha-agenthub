"""Scheduler timer lookups with an explicit satellite must stay on that device."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.timer_executor import _helpers, _reads, _timers
from app.agents.timer_scheduler import TimerScheduler
from app.db.repository import ScheduledTimersRepository

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def scheduler(db_repository):
    dispatcher = MagicMock()
    dispatcher.dispatch = AsyncMock(return_value={})
    scheduler = TimerScheduler(ScheduledTimersRepository, dispatcher=dispatcher)
    with patch.object(_helpers, "_get_scheduler", return_value=scheduler):
        yield scheduler
    await scheduler.stop()


async def _start(scheduler, device, name="pasta", area="kitchen", kind="plain"):
    return await scheduler.schedule(
        logical_name=name, kind=kind, duration_seconds=600, origin_device_id=device, origin_area=area
    )


@pytest.mark.parametrize("action", ["query_timer", "list_timers"])
async def test_reads_follow_the_device_across_rooms(scheduler, action):
    await _start(scheduler, "selected", area="hall")
    await _start(scheduler, "other", name="tea")
    await _start(scheduler, None, name="coffee")
    result = await _reads._handle_read_action(
        action, "", None, None, None, None, area_id="kitchen", device_id="selected"
    )
    assert result["success"]
    assert "pasta" in result["speech"]
    assert "tea" not in result["speech"]
    assert "coffee" not in result["speech"]


@pytest.mark.parametrize("other", [None, "other"])
async def test_no_fallback_to_unassigned_or_other_devices(scheduler, other):
    await _start(scheduler, other)
    scope = {"area_id": "kitchen", "device_id": "selected"}
    assert not await _reads._list_scoped(scheduler, kinds=_helpers.TIMER_KINDS, **scope)
    assert not await _timers._find_timer_rows(scheduler, "", set_seconds=600, **scope)
    result = await _timers._cancel_timer({"action": "cancel_timer", "entity": "pasta"}, **scope)
    assert not result["success"]
    assert len(await scheduler.list()) == 1
    assert len(await _timers._find_timer_rows(scheduler, "pasta", area_id="hall")) == 1


@pytest.mark.parametrize(
    "action", ["pause_timer", "resume_timer", "finish_timer", "cancel_timer", "extend_timer", "snooze_timer"]
)
async def test_same_name_in_same_room_only_changes_selected_timer(scheduler, action):
    await _start(scheduler, "other")
    await _start(scheduler, "selected")
    before = await scheduler.list()
    assert len(before) == 2
    if action == "resume_timer":
        for row in before:
            await scheduler.pause(row["id"])
        before = await scheduler.list(states={"paused"})
    request = {"action": action, "entity": "pasta", "parameters": {"duration": "00:05:00"}}
    scope = {"area_id": "kitchen", "device_id": "selected"}
    if action == "extend_timer":
        result = await _timers._extend_timer(request, language="en", **scope)
    elif action == "snooze_timer":
        result = await _timers._snooze_timer(request, language="en", **scope)
    elif action == "cancel_timer":
        result = await _timers._cancel_timer(request, **scope)
    else:
        result = await _timers._pause_or_resume_or_finish(request, **scope)
    assert result["success"], result
    after = await scheduler.list(states={"pending", "paused"})
    (untouched,) = [row for row in before if row["origin_device_id"] == "other"]
    assert untouched in after
    selected = [row for row in after if row["origin_device_id"] == "selected"]
    if action in {"cancel_timer", "finish_timer"}:
        assert not selected
    else:
        (updated,) = selected
        assert updated["state"] == ("paused" if action == "pause_timer" else "pending")
        assert updated not in before


async def test_alarm_list_keeps_room_scope(scheduler):
    await _start(scheduler, "other", name="meeting", kind="alarm")
    result = await _reads._handle_read_action(
        "list_alarms", "", None, None, None, None, area_id="kitchen", device_id="selected"
    )
    assert "meeting" in result["speech"]
