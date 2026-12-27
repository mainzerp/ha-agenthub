"""Scheduler recovery and state transitions with an isolated clock and dispatcher."""

import asyncio
import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.agents import timer_scheduler
from app.agents.timer_scheduler import TimerScheduler
from app.db.repository import ScheduledTimersRepository

_NOW = int(datetime(2026, 1, 16, 10, tzinfo=UTC).timestamp())


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(timer_scheduler, "time", SimpleNamespace(time=lambda: _NOW, monotonic=time.monotonic))


@pytest.fixture
def repo():
    repository = Mock(spec=ScheduledTimersRepository)
    repository.list_pending.return_value = []
    repository.purge_terminal_older_than.return_value = 0
    return repository


@pytest.fixture
def dispatcher():
    return SimpleNamespace(dispatch=AsyncMock(return_value={}))


@pytest.fixture
async def scheduler(repo, dispatcher):
    instance = TimerScheduler(repo, dispatcher=dispatcher)
    try:
        yield instance
    finally:
        await instance.stop()


def _row(name, kind="plain", *, late=1, **payload):
    return {
        "id": name,
        "logical_name": name,
        "kind": kind,
        "state": "pending",
        "fires_at": _NOW - late,
        "payload_json": json.dumps(payload),
    }


@pytest.mark.parametrize(
    ("kind", "duration", "error"),
    [("unsupported", 60, "Unknown timer kind"), ("plain", -1, "non-negative")],
)
async def test_invalid_schedule_never_persists(scheduler, repo, kind, duration, error):
    with pytest.raises(ValueError, match=error):
        await scheduler.schedule(logical_name="tea", kind=kind, duration_seconds=duration)
    repo.insert.assert_not_awaited()


@pytest.mark.integration
async def test_reschedule_rebuilds_invalid_alarm_payload_and_keeps_identity(db_repository, dispatcher):
    scheduler = TimerScheduler(dispatcher=dispatcher)
    try:
        timer_id = await scheduler.schedule(
            logical_name="Wake", kind="alarm", duration_seconds=3600, payload={"briefing": "yes"}
        )
        original = await ScheduledTimersRepository.get(timer_id)
        assert original["briefing"] == 1
        assert json.loads(original["payload_json"])["briefing"] is True
        await ScheduledTimersRepository.update_scheduled_timer(timer_id, payload_json="{")
        assert await scheduler.reschedule(
            timer_id, logical_name="Work", new_fires_at=_NOW + 7200, new_duration_seconds=7200, briefing=False
        )

        [updated] = await scheduler.list()
        assert updated["id"] == timer_id
        assert updated["logical_name"] == "Work"
        assert updated["duration_seconds"] == 7200 and updated["fires_at"] == _NOW + 7200
        assert json.loads(updated["payload_json"]) == {
            "alarm_label": "Work",
            "scheduled_for_epoch": _NOW + 7200,
            "briefing": False,
        }
        assert await scheduler.cancel() == 0
        assert await scheduler.cancel(logical_name="Wake") == 0
        assert await scheduler.resume(timer_id) is None
        assert await scheduler.cancel(logical_name="Work") == 1
        dispatcher.dispatch.assert_not_awaited()
    finally:
        await scheduler.stop()


async def test_failed_conditional_updates_do_not_interrupt_in_flight_alarm(scheduler, repo, dispatcher):
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def dispatch(request):
        started.set()
        await release.wait()
        return {}

    dispatcher.dispatch.side_effect = dispatch
    repo.mark_fired.side_effect = lambda *_: finished.set()
    timer_id = await scheduler.schedule(logical_name="alarm", kind="alarm", duration_seconds=0)
    await asyncio.wait_for(started.wait(), timeout=2)
    repo.get.return_value = _row(timer_id, "alarm", late=0)
    repo.mark_paused.return_value = False
    repo.update_scheduled_timer.return_value = False

    assert await scheduler.pause(timer_id) is None
    assert not await scheduler.reschedule(timer_id, logical_name="changed")
    release.set()
    await asyncio.wait_for(finished.wait(), timeout=2)
    dispatcher.dispatch.assert_awaited_once()
    repo.mark_fired.assert_awaited_once_with(timer_id, _NOW)


async def test_lost_resume_race_never_fires_even_with_invalid_remaining_time(scheduler, repo, dispatcher):
    row = _row("tea", paused_remaining_seconds="unknown", language="en")
    repo.get.return_value = {**row, "state": "paused"}
    repo.mark_resumed.return_value = False
    assert await scheduler.resume("tea") is None
    repo.mark_resumed.assert_awaited_once_with("tea", fires_at=_NOW, payload_json=json.dumps({"language": "en"}))
    await asyncio.sleep(0)
    dispatcher.dispatch.assert_not_awaited()


@pytest.mark.parametrize(
    "overrides",
    [
        {"freq": "monthly"},
        {"interval": "bad"},
        {"interval": 0},
        {"anchor_time": "25:00:00"},
        {"freq": "weekly", "byweekday": []},
        {"freq": "weekly", "byweekday": ["MO", "invalid"]},
    ],
)
async def test_invalid_recurrence_rings_once_without_creating_a_series(scheduler, repo, dispatcher, overrides):
    recurrence = {"freq": "daily", "anchor_time": "10:00:00", **overrides}
    repo.list_pending.return_value = [_row("wake", "alarm", recurrence=recurrence)]
    await scheduler.start()
    await scheduler.wait_for_overdue_processing()

    dispatcher.dispatch.assert_awaited_once()
    event = dispatcher.dispatch.await_args.args[0].params["task"].context.background_event
    assert event.event_type == "alarm_notification" and event.payload["alarm_name"] == "wake"
    repo.mark_fired.assert_awaited_once_with("wake", _NOW)
    repo.insert.assert_not_awaited()


@pytest.mark.parametrize(
    ("rule", "next_day"),
    [
        ({"freq": "daily", "interval": 3}, 17),
        ({"freq": "weekly", "interval": 2, "byweekday": ["mo", "WE"], "anchor_week": "invalid"}, 19),
    ],
)
async def test_recovery_skips_past_occurrences_without_shifting_the_grid(scheduler, repo, dispatcher, rule, next_day):
    # The first missed occurrence is Monday, January 5. Recovery is Friday, January 16.
    recurrence = {"anchor_time": "10:00:00", "timezone": "UTC", **rule}
    repo.list_pending.return_value = [_row("work", "alarm", late=11 * 86400, recurrence=recurrence, briefing="on")]
    await scheduler.start()
    await scheduler.wait_for_overdue_processing()

    repo.mark_expired.assert_awaited_once_with("work", _NOW)
    repo.insert.assert_awaited_once()
    replacement = repo.insert.await_args.kwargs
    expected = int(datetime(2026, 1, next_day, 10, tzinfo=UTC).timestamp())
    assert replacement["fires_at"] == expected
    assert replacement["briefing"] is True
    assert json.loads(replacement["payload_json"])["scheduled_for_epoch"] == expected
    dispatcher.dispatch.assert_awaited_once()
    event = dispatcher.dispatch.await_args.args[0].params["task"].context.background_event
    assert event.payload["missed"] == [{"name": "work", "kind": "alarm", "due_epoch": _NOW - 11 * 86400}]


async def test_incomplete_persisted_device_actions_never_dispatch(scheduler, repo, dispatcher):
    repo.list_pending.return_value = [
        _row("a", "delayed_action", target_entity="light.desk", target_action="turn_on"),
        {**_row("b", "sleep"), "payload_json": "{"},
        _row("c", "unknown"),
    ]
    await scheduler.start()
    await scheduler.wait_for_overdue_processing()
    dispatcher.dispatch.assert_not_awaited()
    assert repo.mark_fired.await_args_list == [call(name, _NOW) for name in ("a", "b", "c")]


async def test_corrupt_missed_alarm_and_failed_notice_stay_terminal(scheduler, repo, dispatcher, caplog):
    repo.list_pending.return_value = [{**_row("wake", "alarm", late=600), "payload_json": "{"}]
    dispatcher.dispatch.side_effect = TimeoutError()
    await scheduler.start()
    await scheduler.wait_for_overdue_processing()

    repo.mark_expired.assert_awaited_once_with("wake", _NOW)
    repo.insert.assert_not_awaited()
    dispatcher.dispatch.assert_awaited_once()
    assert "missed-timer notification failed" in caplog.text


async def test_overdue_recovery_continues_after_persistence_errors(scheduler, repo, dispatcher):
    repo.list_pending.return_value = [
        _row("old", "sleep", late=600, media_player="media_player.tv"),
        _row("tea"),
        _row("bread", late=0),
    ]
    repo.mark_expired.side_effect = OSError("database unavailable")
    repo.mark_fired.side_effect = [OSError(), OSError(), None]
    await scheduler.start()
    await scheduler.wait_for_overdue_processing()

    assert repo.mark_fired.await_args_list == [call(name, _NOW) for name in ("old", "tea", "bread")]
    events = [entry.args[0].params["task"].context.background_event for entry in dispatcher.dispatch.await_args_list]
    assert [event.payload["timer_name"] for event in events] == ["tea", "bread"]


async def test_terminal_dispatch_error_and_recurrence_failure_do_not_replay_alarm(scheduler, repo, dispatcher):
    recurrence = {"freq": "daily", "anchor_time": "07:00:00", "timezone": "UTC"}
    repo.list_pending.return_value = [_row("wake", "alarm", recurrence=recurrence)]
    dispatcher.dispatch.side_effect = RuntimeError("dispatcher unavailable")
    repo.insert.side_effect = OSError("cannot save next occurrence")
    await scheduler.start()
    await scheduler.wait_for_overdue_processing()

    dispatcher.dispatch.assert_awaited_once()
    repo.insert.assert_awaited_once()
    repo.mark_fired.assert_awaited_once_with("wake", _NOW)


@pytest.mark.parametrize("late", [1, 600])
async def test_shutdown_interrupts_in_flight_recovery_without_finishing_again(scheduler, repo, dispatcher, late):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked_dispatch(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    repo.list_pending.return_value = [_row("tea", late=late)]
    dispatcher.dispatch.side_effect = blocked_dispatch
    await scheduler.start()
    await scheduler.start()
    await asyncio.wait_for(started.wait(), timeout=2)
    await scheduler.stop()

    assert cancelled.is_set()
    repo.list_pending.assert_awaited_once()
    dispatcher.dispatch.assert_awaited_once()
    repo.mark_fired.assert_not_awaited()
    assert repo.mark_expired.await_count == int(late == 600)
