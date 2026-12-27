"""Calendar reads, guarded writes and event scope under partial HA failures."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import calendar_executor as cal

_HOME = "calendar.home"
_WORK = "calendar.work"
_WINDOW = {"start_date_time": "2030-01-01", "end_date_time": "2030-01-10"}
_EVENT = {"uid": "v1", "summary": "Visit", "start": {"date": "2030-01-02"}}


@pytest.fixture
def calendars(monkeypatch):
    entries = [
        SimpleNamespace(entity_id=_HOME, friendly_name="Home"),
        SimpleNamespace(entity_id=_WORK, friendly_name="Work"),
    ]
    index = SimpleNamespace(list_entries=Mock(return_value=entries))
    visible = AsyncMock(return_value=True)
    monkeypatch.setattr(cal, "entity_is_visible", visible)
    ha = AsyncMock()

    async def execute(action, params, *, defaults=(_HOME,), timezone="UTC"):
        return await cal.execute_calendar_action(
            {"action": action, "parameters": params},
            ha,
            index,
            None,
            timezone=timezone,
            default_calendar_ids=list(defaults),
        )

    return execute, ha, index, visible


async def test_partial_read_sorts_all_day_before_timed_then_unknown_and_names_failed_calendar(calendars):
    execute, ha, index, _ = calendars
    ha.get_calendar_events.side_effect = [
        [None, {"summary": "TBD"}, {"summary": "Review", "start": {"dateTime": "2030-01-02T10:00:00Z"}}, _EVENT],
        OSError("offline"),
    ]
    result = await execute("list_events", _WINDOW, defaults=("", _HOME, _HOME, _WORK), timezone="Invalid/Zone")
    assert result["success"] and result["cacheable"] is False
    assert [ev["summary"] for ev in result["metadata"]["events"]] == ["Visit", "Review", "TBD"]
    assert "2030-01-02 10:00" in result["speech"] and "unknown time" in result["speech"]
    assert "Could not read Work" in result["speech"]
    index.list_entries.assert_called_once_with(domains={"calendar"})
    assert ha.get_calendar_events.await_count == 2


@pytest.mark.parametrize(
    ("action", "params"),
    [("list_events", _WINDOW), ("query_event", {"summary": "Visit"}), ("delete_event", {"summary": "Visit"})],
)
async def test_no_visible_calendar_fails_closed_even_when_listing_fails(calendars, action, params):
    execute, ha, index, visible = calendars
    index.list_entries.side_effect = OSError("offline")
    visible.side_effect = RuntimeError("no permissions snapshot")
    result = await execute(action, params)
    assert not result["success"] and "No calendar" in result["speech"]
    assert not ha.mock_calls


@pytest.mark.parametrize(
    ("action", "params"),
    [("list_events", _WINDOW), ("query_event", {"summary": "Visit"}), ("delete_event", {"summary": "Visit"})],
)
async def test_all_calendars_unreadable_is_not_an_empty_search(calendars, action, params):
    execute, ha, _, _ = calendars
    ha.get_calendar_events.side_effect = ha.get_calendar_event_details.side_effect = OSError("offline")
    result = await execute(action, params)
    assert not result["success"] and "Failed" in result["speech"] and "Home" in result["speech"]
    ha.send_ws_command.assert_not_awaited()


@pytest.mark.parametrize("failure", [False, True])
async def test_named_target_does_not_fall_back_to_default_on_resolution_error_or_wrong_domain(
    calendars, monkeypatch, failure
):
    execute, ha, _, _ = calendars
    resolve = AsyncMock(
        return_value={"entity_id": "sensor.work", "friendly_name": "Work", "speech": None, "metadata": {}}
    )
    if failure:
        resolve.side_effect = OSError("offline")
    monkeypatch.setattr(cal, "resolve_entity_deterministic_first", resolve)
    result = await execute("create_event", {"calendar": "Work", "summary": "Visit", "start_date": "2030-01-03"})
    assert not result["success"] and "Work" in result["speech"]
    assert resolve.await_args.kwargs["allowed_domains"] == {"calendar"}
    ha.call_service.assert_not_awaited()


@pytest.mark.parametrize(
    ("index", "ids", "expected"),
    [
        (None, [], "No calendar"),
        ("both", [], "Which one"),
        ("both", [_WORK], None),
    ],
)
async def test_single_target_resolution_never_silently_picks_first_calendar(calendars, index, ids, expected):
    _, ha, both, _ = calendars
    entity, name, problem = await cal._resolve_calendar_entity(
        {}, ha, both if index else None, None, None, default_calendar_ids=ids
    )
    if expected:
        assert entity is None and expected in problem
    else:
        assert (entity, name, problem) == (_WORK, "Work", None)


@pytest.mark.parametrize(
    ("action", "params", "reason"),
    [
        ("create_event", {}, "required"),
        ("create_event", {"start_date": "2030-02-30"}, "start time"),
        ("create_event", {"start_date_time": "2030-01-02T09:00", "end_date_time": "2030-01-03"}, "end time"),
        ("delete_event", {"start_date": "bad date"}, "time"),
        ("update_event", {"new_start_date": "not a date"}, "new event time"),
    ],
)
async def test_invalid_times_rejected_before_home_assistant(calendars, action, params, reason):
    execute, ha, _, _ = calendars
    result = await execute(action, {"summary": "Visit", **params})
    assert not result["success"] and reason in result["speech"]
    assert not ha.mock_calls


async def test_all_day_end_uses_local_day_and_aware_event_preserves_offset(calendars):
    execute, ha, _, _ = calendars
    day = {"summary": "Visit", "start_date": "2030-01-02", "end_date_time": "2030-01-04T23:10:00Z"}
    result = await execute("create_event", day, timezone="Europe/Berlin")
    assert result["success"] and result["service_data"]["end_date"] == "2030-01-05"
    timed = {"summary": "Visit", "start_date_time": "2030-01-02T09:00:00+02:00"}
    result = await execute("create_event", timed)
    assert result["success"] and not result["cacheable"]
    ha.call_service.assert_awaited_with(
        "calendar", "create_event", _HOME, {**timed, "end_date_time": "2030-01-02T10:00:00+02:00"}
    )


async def test_create_service_error_is_not_acknowledged(calendars):
    execute, ha, _, _ = calendars
    ha.call_service.side_effect = OSError("offline")
    result = await execute("create_event", {"summary": "Visit", "start_date": "2030-01-02"})
    assert not result["success"] and result["entity_id"] == _HOME and "offline" in result["speech"]


async def test_missing_event_details_support_prevents_delete(calendars):
    execute, ha, _, _ = calendars
    ha.get_calendar_event_details = None
    result = await execute("delete_event", {"summary": "Visit"})
    assert not result["success"] and "cannot delete" in result["speech"]
    ha.send_ws_command.assert_not_awaited()


@pytest.mark.parametrize(
    ("event", "changes", "message"),
    [
        ({"uid": None}, {"new_summary": "Lunch"}, "identifiers"),
        ({"start": None}, {"new_summary": "Lunch"}, "current time"),
        ({}, {"new_end_date_time": "2030-01-02T13:00"}, "both be dates"),
        ({}, {"new_end_date": "2030-01-01"}, "after its start"),
    ],
)
async def test_update_rejects_missing_identifiers_or_inconsistent_intervals(calendars, event, changes, message):
    execute, ha, _, _ = calendars
    ha.get_calendar_event_details.return_value = [{**_EVENT, **event}]
    result = await execute("update_event", {"summary": "Visit", **changes})
    assert not result["success"] and message in result["speech"]
    ha.send_ws_command.assert_not_awaited()


async def test_only_local_midnight_matches_an_all_day_occurrence_when_moving_it_to_a_time(calendars):
    execute, ha, _, _ = calendars
    occurrence = {**_EVENT, "recurrence_id": "2030-01-02", "location": "Hall"}
    start = "2030-01-03T10:00:00+01:00"
    ha.get_calendar_event_details.side_effect = [
        [occurrence, {**_EVENT, "uid": "other", "start": None}],
        [{**occurrence, "start": {"dateTime": start}}],
    ]
    result = await execute(
        "update_event",
        {"start_date_time": "2030-01-01T23:00:00Z", "new_start_date_time": start},
        timezone="Europe/Berlin",
    )
    assert result["success"] and not result["cacheable"]
    ha.send_ws_command.assert_awaited_once_with(
        "calendar/event/update",
        entity_id=_HOME,
        uid="v1",
        recurrence_id="2030-01-02",
        event={"summary": "Visit", "location": "Hall", "dtstart": start, "dtend": "2030-01-03T11:00:00+01:00"},
    )
    assert ha.get_calendar_event_details.await_count == 2


async def test_ws_rejection_does_not_attempt_verification_or_report_success(calendars):
    execute, ha, _, _ = calendars
    ha.get_calendar_event_details.return_value = [_EVENT]
    ha.send_ws_command.side_effect = OSError("declined")
    result = await execute("update_event", {"summary": "Visit", "new_summary": "Lunch"})
    assert not result["success"] and "declined" in result["speech"]
    ha.get_calendar_event_details.assert_awaited_once()


@pytest.mark.parametrize("stage", ["fetch", "create", "dispatch", "verification"])
async def test_cancellation_propagates_through_calendar_io(calendars, stage):
    execute, ha, _, _ = calendars
    ha.get_calendar_event_details.return_value = [_EVENT]
    if stage == "create":
        ha.call_service.side_effect = asyncio.CancelledError
    elif stage == "dispatch":
        ha.send_ws_command.side_effect = asyncio.CancelledError
    else:
        ha.get_calendar_event_details.side_effect = ([[_EVENT]] if stage == "verification" else []) + [
            asyncio.CancelledError()
        ]
    with pytest.raises(asyncio.CancelledError):
        await execute(
            "create_event" if stage == "create" else "delete_event", {"summary": "Visit", "start_date": "2030-01-02"}
        )
    assert ha.send_ws_command.await_count == int(stage in {"dispatch", "verification"})
