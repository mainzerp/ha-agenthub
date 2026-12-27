"""Replay and storage must preserve live fallback when optional systems fail."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import cache_orchestrator as orchestration
from app.agents.cache_orchestrator import CacheOrchestrator
from app.analytics.tracer import SpanCollector
from app.cache import cache_manager
from app.cache.cache_manager import ActionReplayOutcome, ActionReplayRejected, CacheManager
from app.cache.sqlite_cache_store import COLLECTION_ACTION_CACHE, COLLECTION_ROUTING_CACHE, SqliteCacheStore
from app.models.cache import CachedAction
from app.security.sensitive_actions import SensitiveActionBlocked

_QUERY = "turn on the desk lamp"
_TARGET = "light.desk"
_AGENT = "light-agent"


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_manager, "track_cache_event_background", Mock())
    monkeypatch.setattr(orchestration, "track_request_background", Mock())
    monkeypatch.setattr(orchestration, "track_cache_event_background", Mock())
    monkeypatch.setattr(orchestration.SettingsRepository, "get_value", AsyncMock(return_value=None))
    with closing(SqliteCacheStore(str(tmp_path / "cache.db"))) as store:
        yield CacheManager(store)


def _store_action(manager, service="light/turn_on"):
    manager.action_cache.store(
        query_text=_QUERY,
        agent_id=_AGENT,
        cached_action=CachedAction(service=service, entity_id=_TARGET),
        response_text="On.",
    )


@pytest.mark.parametrize("service", ["invalid", "light/", "/turn_on", "switch/turn_on"])
async def test_malformed_commands_never_replay_or_use_cached_route(manager, service):
    _store_action(manager, service)
    manager.store_routing(_QUERY, _AGENT, 0.9)
    execute = AsyncMock()
    result = await CacheOrchestrator(manager).try_cache_replay(
        user_text=_QUERY,
        check_visibility=AsyncMock(return_value=True),
        exec_cached_action=execute,
    )
    assert result == (None, None)
    execute.assert_not_awaited()
    assert manager.action_cache.count() == 0
    assert manager.get_deletion_stats()["deletions"] == {"invalid_command": 1}


@pytest.mark.parametrize("meta", [{}, {"cached_action": "{"}, {"cached_action": {"entity_id": _TARGET}}])
async def test_undecodable_rows_are_removed_without_ha_or_routing_skip(manager, meta):
    key = manager.action_cache.make_entry_id(_QUERY)
    manager._cache_store.upsert(COLLECTION_ACTION_CACHE, [key], [_QUERY], metadatas=[meta])
    execute = AsyncMock()
    result = await manager.try_replay_action(
        query_text=_QUERY, check_visibility=AsyncMock(return_value=True), execute_cached_action=execute
    )
    assert isinstance(result, ActionReplayRejected)
    assert result.reason == "invalid_command" and not result.allow_routing_skip
    assert manager.action_cache.count() == 0
    execute.assert_not_awaited()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [("agent", "agent_unavailable"), ("visibility", "visibility_rejected"), ("delete", "visibility_rejected")],
)
async def test_visibility_errors_refuse_replay_even_when_eviction_fails(manager, monkeypatch, failure, reason):
    _store_action(manager)
    execute = AsyncMock()
    visible = AsyncMock(side_effect=RuntimeError("Visibility unavailable"))
    known = AsyncMock(return_value=True)
    if failure == "agent":
        known.side_effect = RuntimeError("Registry unavailable")
    elif failure == "delete":
        monkeypatch.setattr(manager._cache_store, "delete", Mock(side_effect=sqlite3.OperationalError("Busy")))
    result = await manager.try_replay_action(
        query_text=_QUERY, check_visibility=visible, check_agent=known, execute_cached_action=execute
    )
    assert isinstance(result, ActionReplayRejected) and result.reason == reason
    assert manager.action_cache.count() == int(failure == "delete")
    assert manager.get_deletion_stats()["deletions"] == ({} if failure == "delete" else {reason: 1})
    execute.assert_not_awaited()


async def test_sensitive_replay_returns_approval_marker_and_drops_row(manager):
    _store_action(manager)
    deny = SensitiveActionBlocked("light", "turn_on", [_TARGET], "approval")
    result = await manager.try_replay_action(
        query_text=_QUERY,
        check_visibility=AsyncMock(return_value=True),
        execute_cached_action=AsyncMock(side_effect=deny),
    )
    assert result.reason == "replay_failed"
    assert result.details == {"entity_id": _TARGET, "approval_blocked": True}
    assert manager.action_cache.count() == 0
    assert manager.get_deletion_stats()["deletions"] == {"sensitive": 1}


async def test_unavailable_index_cannot_replay_or_skip_classification(manager, monkeypatch):
    _store_action(manager)
    manager.store_routing(_QUERY, _AGENT, 1, entity_ids=[_TARGET])
    visible = AsyncMock(side_effect=RuntimeError("Missing visibility rules"))
    monkeypatch.setattr(orchestration, "entity_is_visible", visible)

    class Index:
        async def get_by_id_async(self, entity_id):
            raise RuntimeError("Index unavailable")

    cache = CacheOrchestrator(manager, entity_index=Index())
    execute = AsyncMock()
    assert await cache.try_cache_replay(user_text=_QUERY, exec_cached_action=execute) == (None, None)
    execute.assert_not_awaited()
    visible.assert_awaited_once()
    assert manager.action_cache.count() == manager._cache_store.count(COLLECTION_ROUTING_CACHE) == 0


async def test_lookup_and_diagnostic_read_failures_never_replay_or_prevent_invalidation(manager, monkeypatch):
    _store_action(manager)
    execute = AsyncMock()
    monkeypatch.setattr(manager._cache_store, "get", Mock(side_effect=sqlite3.OperationalError("Busy")))
    assert (
        await manager.try_replay_action(
            query_text=_QUERY, check_visibility=AsyncMock(return_value=True), execute_cached_action=execute
        )
        is None
    )
    execute.assert_not_awaited()
    manager.invalidate_action(manager.action_cache.make_entry_id(_QUERY))
    assert manager.action_cache.count() == 0


@pytest.mark.parametrize("reminder", ["Appointment at nine.", RuntimeError("Calendar offline")])
async def test_replay_finalization_uses_current_reminder_and_survives_trace_failure(manager, reminder):
    injector = SimpleNamespace(inject_reminders=AsyncMock(side_effect=[reminder]))
    create_trace = AsyncMock(side_effect=RuntimeError("Trace offline"))
    cache = CacheOrchestrator(
        manager,
        calendar_injector=injector,
        create_trace=create_trace,
        merge_voice_followup_and_organic=lambda text, **kwargs: (text, True),
    )
    hit = ActionReplayOutcome(
        kind="full_hit",
        entry_id="key",
        agent_id=_AGENT,
        response_text="On. Old reminder.",
        original_response_text="On",
        replay_result={"success": True, "entity_id": _TARGET},
    )
    result = await cache.finalize_action_replay_hit(hit, "turn", _QUERY, SpanCollector("trace"))
    expected = "On. Appointment at nine." if isinstance(reminder, str) else "On"
    assert result["speech"] == expected
    assert result["action_executed"] == hit.replay_result
    assert result["voice_followup"]
    create_trace.assert_awaited_once()
    assert create_trace.await_args.args[3] == expected


@pytest.mark.parametrize(
    ("agent", "action", "write_attempts"),
    [
        ("send-agent", {"action": "send"}, 0),
        ("climate-agent", {"action": "set_temperature"}, 0),
        ("climate-agent", {"action": "set_temperature", "executed_command": {"domain": "climate"}}, 0),
        (_AGENT, {"action": "turn_on"}, 1),
        (_AGENT, {"action": "query_light"}, 1),
        (_AGENT, {"action": ""}, 1),
    ],
)
async def test_unverified_commands_and_failed_writes_do_not_report_storage(
    manager, monkeypatch, agent, action, write_attempts
):
    unavailable = Mock(side_effect=sqlite3.OperationalError("Busy"))
    monkeypatch.setattr(manager._cache_store, "upsert", unavailable)
    cache = CacheOrchestrator(manager)
    result = await cache.store_after_dispatch(
        user_text=_QUERY,
        language="en",
        target_agent=agent,
        condensed_task=_QUERY,
        confidence=1.0,
        speech="On.",
        has_error=False,
        action_executed={"success": True, "entity_id": _TARGET, **action},
    )
    assert result == (False, False)
    assert unavailable.call_count == write_attempts
    assert manager.action_cache.count() == manager._cache_store.count(COLLECTION_ROUTING_CACHE) == 0
