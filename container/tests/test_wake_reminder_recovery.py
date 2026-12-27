"""Reminder selection, device-independent deduplication and cancellation on a voice turn."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.agents import calendar_injector as calendar

_NOW = datetime(2030, 1, 3, 7, 0, tzinfo=UTC)
_SHARED = "calendar.shared"
_PRIVATE = "calendar.personal"


@pytest.fixture
def env(monkeypatch):
    clock = Mock(wraps=datetime)
    clock.now.return_value = _NOW
    monkeypatch.setattr(calendar, "datetime", clock)
    home = AsyncMock(return_value=SimpleNamespace(timezone="Europe/Berlin"))
    monkeypatch.setattr("app.ha_client.home_context.home_context_provider.get", home)
    settings = {"calendar.reminder_injection.lookahead_hours": "48"}
    monkeypatch.setattr(calendar.SettingsRepository, "get_value", AsyncMock(side_effect=settings.get))
    enabled = AsyncMock(return_value=[_PRIVATE, _SHARED])
    universal = AsyncMock(return_value=[_SHARED])
    monkeypatch.setattr(calendar.CalendarEntitySettingsRepository, "get_enabled_entity_ids", enabled)
    monkeypatch.setattr(calendar.CalendarEntitySettingsRepository, "get_universal_entity_ids", universal)
    recorded = set()
    seen = AsyncMock(side_effect=lambda *key: key in recorded)
    mark = AsyncMock(side_effect=lambda *key: recorded.add(key))
    monkeypatch.setattr(calendar.CalendarReminderStateRepository, "has_fired", seen)
    monkeypatch.setattr(calendar.CalendarReminderStateRepository, "mark_fired", mark)
    ha = AsyncMock()
    llm = AsyncMock(return_value="Reminder")
    index = SimpleNamespace(
        list_entries=Mock(return_value=[SimpleNamespace(entity_id=_SHARED, friendly_name="Shared")])
    )
    injector = calendar.CalendarReminderInjector(ha, index, llm)
    user = {"id": 21, "calendar_entity_ids_json": json.dumps([_PRIVATE]), "reminder_offsets_json": "[15,60,1440]"}
    resolve = AsyncMock(return_value=user)
    monkeypatch.setattr(injector._user_resolver, "resolve_user", resolve)
    return SimpleNamespace(
        inject=injector.inject_reminders,
        injector=injector,
        index=index,
        home=home,
        resolve=resolve,
        user=user,
        enabled=enabled,
        universal=universal,
        seen=seen,
        mark=mark,
        ha=ha,
        llm=llm,
    )


async def test_user_only_hears_shared_event_once_across_satellites_even_with_partial_ha_failure(env):
    start = "2030-01-03T08:10:00"
    event = {"summary": "Team breakfast", "start": {"dateTime": start}}
    env.user["calendar_entity_ids_json"] = json.dumps([_PRIVATE, _SHARED, "calendar.disabled"])
    env.universal.return_value = [_SHARED, "calendar.disabled"]
    env.user["reminder_offsets_json"] = '[null, "bad", 15, 60, 15]'
    env.ha.get_calendar_events.side_effect = [
        OSError("unavailable"),
        {_SHARED: {"events": [None, event]}},
        [],
        [{**event, "start": start}],
    ]
    first = await env.inject("First request", "sat-a", "kitchen", user_id="owner", identity_source="voice")
    second = await env.inject("Second request", "sat-b", "hall", user_id="owner", identity_source="voice")
    assert first == "Reminder" and second is None
    env.resolve.assert_awaited_with("Second request", "sat-b", "hall", user_id="owner", identity_source="voice")
    assert [c.args[0] for c in env.ha.get_calendar_events.await_args_list] == [_PRIVATE, _SHARED, _PRIVATE, _SHARED]
    env.llm.assert_awaited_once()
    env.mark.assert_awaited_once()
    event_key, entity, mapping, minutes = env.mark.await_args.args
    assert event_key.startswith("sum:") and (entity, mapping, minutes) == (_SHARED, 21, 15)
    assert env.seen.await_args_list == [call(event_key, _SHARED, 21, 15)] * 2


async def test_anonymous_and_malformed_mapping_receive_only_enabled_universal_events(env):
    env.resolve.side_effect = [None, {**env.user, "calendar_entity_ids_json": '{"calendar":"personal"}'}]
    env.ha.get_calendar_events.return_value = [
        {"summary": "Holiday", "uid": "shared-event", "start": {"date": "2030-01-04"}}
    ]
    env.llm.return_value = '""'
    for _ in range(2):
        result = await env.inject(None, language="de-DE")
        assert "Holiday" in result and "00:00" not in result
    assert [c.args[0] for c in env.ha.get_calendar_events.await_args_list] == [_SHARED, _SHARED]
    assert env.mark.await_args_list == [call("shared-event", _SHARED, 0, 1440), call("shared-event", _SHARED, 21, 1440)]


@pytest.mark.parametrize("reason", ["offsets", "disabled", "malformed", "outside_window"])
async def test_unusable_or_disabled_events_never_consume_a_reminder(env, reason):
    env.universal.return_value = []
    if reason == "offsets":
        env.user["reminder_offsets_json"] = '[0,-1,"invalid"]'
    elif reason == "disabled":
        env.enabled.return_value = []
    elif reason == "malformed":
        env.ha.get_calendar_events.return_value = {_PRIVATE: {"events": "wrong type"}}
    else:
        env.user["reminder_offsets_json"] = "[15]"
        env.ha.get_calendar_events.return_value = [
            {"summary": "No date", "start": None},
            {"summary": "Past", "start": "2030-01-03T07:59:00"},
            {"summary": "Future", "start": "2030-01-03T09:00:00"},
        ]
    assert await env.inject("Request") is None
    if reason in {"offsets", "disabled"}:
        env.ha.get_calendar_events.assert_not_awaited()
    env.llm.assert_not_awaited()
    env.mark.assert_not_awaited()


@pytest.mark.parametrize("stage", ["calendar", "timezone", "llm"])
async def test_cancelled_turn_can_still_deliver_reminder_on_a_later_turn(env, stage):
    env.universal.return_value = []
    env.ha.get_calendar_events.return_value = [{"summary": "Call", "uid": "call", "start": "2030-01-03T07:10:00Z"}]
    operation = {"calendar": env.ha.get_calendar_events, "timezone": env.home, "llm": env.llm}[stage]
    operation.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await env.inject("Question")
    env.mark.assert_not_awaited()
    operation.side_effect = None
    assert await env.inject("Next question") == "Reminder"
    env.mark.assert_awaited_once_with("call", _PRIVATE, 21, 15)


@pytest.mark.parametrize(
    ("offset", "start", "description"),
    [
        (15, "2030-01-03T07:15:00", "in 15 minutes"),
        (60, "2030-01-03T08:00:00", "in one hour"),
        (45, "2030-01-03T07:45:00", "in 45 minutes"),
        (1440, "2030-01-03T18:00:00", "today at 18:00"),
        (2880, "2030-01-05T06:00:00", "on 2030-01-05 at 06:00"),
    ],
)
async def test_unavailable_home_timezone_uses_utc_and_empty_llm_reply_falls_back_once(env, offset, start, description):
    env.home.side_effect = TimeoutError
    env.universal.return_value = []
    env.user["reminder_offsets_json"] = json.dumps([offset])
    env.ha.get_calendar_events.return_value = [{"summary": "Visit", "uid": "visit", "start": start}]
    env.llm.return_value = " "
    text = await env.inject("Question")
    assert "Visit" in text
    env.llm.assert_awaited_once()
    assert description in env.llm.await_args.args[0][1]["content"]
    assert env.llm.await_args.kwargs["retry_on_timeout"] is False
    env.mark.assert_awaited_once_with("visit", _PRIVATE, 21, offset)


async def test_sync_calendar_index_preserves_explicitly_disabled_settings(env, monkeypatch):
    existing = AsyncMock(return_value={"enabled": 0})
    upsert = AsyncMock()
    monkeypatch.setattr(calendar.CalendarEntitySettingsRepository, "get", existing)
    monkeypatch.setattr(calendar.CalendarEntitySettingsRepository, "upsert", upsert)
    env.enabled.return_value = []
    assert await env.injector._get_enabled_calendar_entities() == []
    env.index.list_entries.assert_called_once_with(domains={"calendar"})
    existing.assert_awaited_once_with(_SHARED)
    upsert.assert_not_awaited()
