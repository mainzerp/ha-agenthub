"""Preference ownership, tool admission and shared cache boundaries."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.cache_orchestrator import CacheOrchestrator
from app.agents.conversation_manager import ConversationManager
from app.agents.conversation_scope import ConversationIdentity, conversation_identity
from app.agents.preference_hints import preference_hints
from app.agents.preference_tool import PreferenceTool
from app.agents.preferences import (
    PreferenceTurn,
    bind_preferences,
    current_preferences,
    prepare_preferences,
    requires_live_resolution,
)
from app.cache.cache_manager import ActionReplayRejected, CacheManager
from app.cache.vector_store import VectorStore
from app.db.repositories.preferences import PreferenceRepository
from app.models.agent import TaskContext
from tests.helpers import make_action_cache_entry, make_ingress_task


@pytest.mark.parametrize(
    ("source", "account", "profile", "linked", "owner"),
    [
        ("ha", "shared", None, None, None),
        ("ha", "shared", 1, None, None),
        ("ha", "other", 1, "anna", None),
        ("ha", "anna", 1, "anna", "anna"),
        ("ha", None, 1, "anna", "anna"),
        ("ha", None, None, "late", None),
        ("openai", "anna", None, None, "anna"),
        ("openai", None, None, None, None),
        ("chat", "admin", None, None, None),
        ("ai_task", "anna", None, None, None),
        ("api", "anna", None, None, None),
    ],
)
async def test_owner(source, account, profile, linked, owner):
    lookup = AsyncMock()
    lookup.wait_ha_user_id.return_value = linked
    with conversation_identity(ConversationIdentity(account, profile)):
        await bind_preferences(TaskContext(user_id=account, source=source), lookup)
        assert current_preferences().owner == owner
    assert current_preferences() is None


async def test_only_direct_live_turn_can_manage():
    with conversation_identity(ConversationIdentity("anna")):
        marker = ("general-agent", "[PREFERENCE]", 1.0)
        await bind_preferences(TaskContext(source="openai", user_id="anna", injection_detected=True), None)
        await prepare_preferences([marker], "untrusted", live=True)
        assert current_preferences().owner is None
        await bind_preferences(TaskContext(source="openai", user_id="anna"), None)
        await prepare_preferences([marker], "cached", live=False)
        assert not current_preferences().manage
        await prepare_preferences([marker, ("timer-agent", "start timer", 0.9)], "compound", live=True)
        assert not current_preferences().manage
        await prepare_preferences([marker], "current request", live=True)
        assert current_preferences().manage and current_preferences().request == "current request"


async def test_personalized_replay_keeps_row_for_others(monkeypatch):
    entry = make_action_cache_entry(query_text="turn on kitchen light", agent_id="light-agent")
    store = MagicMock(spec=VectorStore)
    store.count.return_value = 0
    manager = CacheManager(store)
    manager._action_cache.lookup_with_id = MagicMock(return_value=("entry", entry, 1.0))
    manager._action_cache.invalidate_by_entry_id = MagicMock()
    execute = AsyncMock(return_value={"success": True, "entity_id": entry.cached_action.entity_id})
    monkeypatch.setattr("app.cache.cache_manager.track_cache_event_background", MagicMock())
    lookup = AsyncMock(return_value=[{"kind": "lighting", "room": "kitchen", "value": "30%"}])
    monkeypatch.setattr(PreferenceRepository, "list_for", lookup)

    async def replay():
        return await manager.try_replay_action(
            query_text=entry.query_text,
            language=entry.language,
            check_visibility=AsyncMock(return_value=True),
            execute_cached_action=execute,
            requires_live_resolution=requires_live_resolution,
        )

    with conversation_identity(ConversationIdentity("anna")):
        await bind_preferences(TaskContext(source="openai", user_id="anna"), None)
        assert not await requires_live_resolution("climate-agent")
        lookup.assert_not_awaited()
        rejected = await replay()
        assert isinstance(rejected, ActionReplayRejected) and rejected.reason == "personal_defaults"
        execute.assert_not_awaited()
        await prepare_preferences([("light-agent", "lights", 1.0)], "lights", live=False)
        lookup.assert_awaited_once_with("anna")
        assert not await requires_live_resolution("music-agent")
        other = ConversationIdentity("bob")
        other.preferences = PreferenceTurn("bob", items=[{"kind": "station", "room": "", "value": "Jazz"}], loaded=True)
        with conversation_identity(other):
            assert (await replay()).kind == "full_hit"
            assert await requires_live_resolution("music-agent")
        assert current_preferences().owner == "anna"
    execute.assert_awaited_once()
    manager._action_cache.invalidate_by_entry_id.assert_not_called()


@pytest.mark.integration
async def test_mapped_chat_preference_on_show_keeps_only_scoped_history(db_repository, monkeypatch):
    marker = [("general-agent", "[PREFERENCE]", 1.0)]
    chat = TaskContext(source="openai", user_id="anna")
    with conversation_identity(ConversationIdentity("anna")):
        await bind_preferences(chat, None)
        await prepare_preferences(marker, "My favorite station is SWR3", live=True)
        result = await PreferenceTool(current_preferences()).execute(
            {"operation": "save", "kind": "station", "value": "SWR3"}
        )
        assert result == "saved"

    lookup = AsyncMock()
    lookup.wait_ha_user_id.return_value = "anna"
    show = TaskContext(source="ha", device_id="show")
    cache = MagicMock()
    orchestrator = CacheOrchestrator(cache_manager=cache, entity_index=None, ha_client=None, agent_registry=None)
    memory = MagicMock()
    monkeypatch.setattr("app.agents.conversation_manager.get_memory_service", memory)
    history = ConversationManager()
    with conversation_identity(ConversationIdentity(None, 1)):
        await bind_preferences(show, lookup)
        await prepare_preferences([("music-agent", "Play radio", 1.0)], "Play radio", live=False)
        assert "SWR3" in preference_hints("music-agent", [])
        assert preference_hints("media-agent", []) is None
        assert not await requires_live_resolution("media-agent")
        assert await orchestrator.store_after_dispatch(
            user_text="Play radio",
            language="en",
            target_agent="music-agent",
            condensed_task="Play radio",
            confidence=1.0,
            speech="Playing SWR3",
            original_response_text="Playing SWR3",
            action_executed={"success": True, "action": "play_media", "entity_id": "media_player.kitchen"},
            has_error=False,
            task=make_ingress_task("Play radio", "cid", show),
        ) == (False, False)
        assert not cache.method_calls
        await history.store_turn("cid", "Play radio", "Playing SWR3", agent_id="music-agent", speaker_profile_id=1)
        assert await history.get_turns("cid")
        memory.assert_not_called()
    with conversation_identity(ConversationIdentity(None, 2)):
        lookup.wait_ha_user_id.return_value = "bob"
        await bind_preferences(show, lookup)
        await prepare_preferences([("music-agent", "Play radio", 1.0)], "Play radio", live=True)
        assert preference_hints("music-agent", []) is None
        assert not await history.get_turns("cid")
    with conversation_identity(ConversationIdentity("anna")):
        await bind_preferences(chat, None)
        await prepare_preferences(marker, "Forget my station", live=True)
        result = await PreferenceTool(current_preferences()).execute({"operation": "forget", "kind": "station"})
        assert result == "removed"
        assert await PreferenceRepository.list_for("anna") == []
