"""Alarm schedules and cancellations must remain scoped to a verified time and destination."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents import timer_scheduler
from app.agents.timer_executor import _alarms, _helpers, execute_timer_action

# Saturday before the European spring clock change, at 08:00 local.
_NOW = int(datetime.fromisoformat("2027-03-27T07:00:00+00:00").timestamp())
_TOMORROW = int(datetime.fromisoformat("2027-03-28T06:00:00+00:00").timestamp())


@pytest.fixture
def env(monkeypatch):
    scheduler = AsyncMock()
    scheduler.schedule.return_value = "id-1"
    monkeypatch.setattr(_helpers, "_get_scheduler", lambda: scheduler)
    monkeypatch.setattr(_alarms, "time", SimpleNamespace(time=lambda: _NOW))

    async def execute(params, *, action="set_datetime", room="bedroom"):
        return await execute_timer_action(
            {"action": action, "parameters": params},
            None,
            None,
            None,
            device_id="source-satellite",
            area_id=room,
            language="de",
            timezone="Europe/Berlin",
        )

    return SimpleNamespace(execute=execute, scheduler=scheduler)


@pytest.mark.parametrize("when", ["2027-03-28 08:00:00", "2027-03-28T06:00:00+00:00", "2027-03-28T08:00:00+02:00"])
async def test_alarm_across_dst_preserves_wall_clock_calendar_choices_and_origin(env, when):
    result = await env.execute(
        {"datetime": when, "briefing": "true", "label": "Wake", "calendar_entity_ids": [" calendar.home ", ""]}
    )
    assert result["success"] and result["metadata"]["fires_at"] == _TOMORROW
    assert result["metadata"]["scheduler_alarm_id"] == "id-1"
    env.scheduler.schedule.assert_awaited_once_with(
        kind="alarm",
        logical_name="Wake",
        duration_seconds=23 * 3600,
        briefing=True,
        origin_device_id="source-satellite",
        origin_area="bedroom",
        payload={
            "scheduled_for_epoch": _TOMORROW,
            "briefing": True,
            "alarm_label": "Wake",
            "language": "de",
            "timezone": "Europe/Berlin",
            "calendar_entity_ids": ["calendar.home"],
        },
    )


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({}, "Provide one"),
        ({"datetime": "2027-03-27 08:00:00"}, "future"),
        ({"datetime": "2027-03-27T06:59:59Z"}, "future"),
        ({"time": "25:00"}, "Invalid time"),
        ({"date": "tomorrow", "time": "08:99"}, "Invalid time"),
        ({"time": "09:00", "recurrence": "weekly"}, "recurrence payload"),
        ({"time": "09:00", "recurrence": {"freq": "daily", "interval": "invalid"}}, "recurrence interval"),
        ({"time": "09:00", "recurrence": {"freq": "weekly", "interval": 0}}, "recurrence interval"),
    ],
)
async def test_unusable_alarm_parameters_never_schedule_an_immediate_or_one_off_ring(env, params, reason):
    result = await env.execute(params)
    assert not result["success"] and reason in result["speech"]
    env.scheduler.schedule.assert_not_awaited()


@pytest.mark.parametrize("stage", ["invalid_rule", "unschedulable"])
async def test_failed_weekly_recurrence_computation_never_defaults_to_tomorrow(env, monkeypatch, stage):
    if stage == "invalid_rule":
        monkeypatch.setattr(timer_scheduler, "_load_recurrence", lambda _: None)
    else:
        monkeypatch.setattr(timer_scheduler, "_compute_next_recurring_fire_epoch", lambda *args, **kwargs: None)
    result = await env.execute({"time": "07:00", "recurrence": {"freq": "weekly", "byweekday": ["MO"]}})
    assert not result["success"] and "first occurrence" in result["speech"]
    env.scheduler.schedule.assert_not_awaited()


@pytest.mark.parametrize("request_scope", [{"timer_scope": "all"}, {"target_area": "hall"}])
async def test_unspecific_remote_alarm_scope_requires_clarification_before_writing(env, request_scope):
    result = await env.execute({"time": "09:00", **request_scope})
    assert result["voice_followup"] and not result["success"] and not result["cacheable"]
    env.scheduler.schedule.assert_not_awaited()


def _pending(identity, room, fires_at=_TOMORROW):
    return {"id": identity, "logical_name": "Morning", "origin_area": room, "fires_at": fires_at}


async def test_cancel_uses_the_same_rolling_weekday_as_creation_after_a_dst_transition(env):
    params = {"time": "07:00", "date": "SA"}
    created = await env.execute(params)
    expected = int(datetime.fromisoformat("2027-04-03T07:00:00+02:00").timestamp())
    assert created["metadata"]["fires_at"] == expected
    env.scheduler.list.return_value = [
        _pending("nearer", "bedroom", _TOMORROW - 3600),
        _pending("next-week", "bedroom", expected),
        _pending("other", "hall", expected),
    ]
    result = await env.execute(params, action="cancel_alarm")
    assert result["success"] and result["metadata"]["id"] == "next-week"
    env.scheduler.cancel.assert_awaited_once_with(id_="next-week")


@pytest.mark.parametrize("selector", [{"datetime": "2027-03-28T09:30:00"}, {"date": "tomorrow", "time": "09:30"}])
@pytest.mark.parametrize("name", ["", "Study"])
async def test_unmatched_cancellation_never_cancels_another_alarm_in_scope_or_elsewhere(env, selector, name):
    env.scheduler.list.return_value = [_pending("first", "bedroom"), _pending("second", "hall")]
    result = await env.execute({**selector, "name": name}, action="cancel_alarm")
    assert not result["success"] and result["metadata"]["status"] == "not_found"
    assert "09:30:00" in result["speech"]
    if name:
        assert name in result["speech"]
    env.scheduler.cancel.assert_not_awaited()


async def test_duplicate_matches_after_changing_rooms_require_a_followup(env):
    env.scheduler.list.return_value = [_pending("second", "office"), _pending("first", "hall")]
    result = await env.execute({"date": "tomorrow", "time": "08:00"}, action="cancel_alarm")
    assert not result["success"] and result["voice_followup"]
    assert result["metadata"]["status"] == "ambiguous"
    assert [row["id"] for row in result["metadata"]["candidates"]] == ["first", "second"]
    assert "2027-03-28 08:00:00" in result["speech"]
    env.scheduler.cancel.assert_not_awaited()
