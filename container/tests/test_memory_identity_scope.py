"""Exercise session-memory ranking and continuation against real conversation rows."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.conversation_scope import (
    ConversationIdentity,
    conversation_device,
    conversation_identity,
    history_scope,
)
from app.db.repository import ConversationRepository, MemoryRepository, SettingsRepository
from app.memory.service import MemoryService

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def recall(db_repository, monkeypatch):
    store = MagicMock(vec_available=True)
    store.search_async = AsyncMock(return_value=[])
    engine = MagicMock(embed=AsyncMock(return_value=[1.0]))
    monkeypatch.setattr("app.memory.service.get_embedding_engine", AsyncMock(return_value=engine))
    service = MemoryService(store)
    monkeypatch.setattr(service, "is_enabled", AsyncMock(return_value=True))

    async def add(text, device, speaker, *, account="shared", effective="shared", legacy=False):
        identity = ConversationIdentity(user_id=account)
        identity.speaker_profile_id = speaker
        with conversation_identity(identity):
            row_id = await ConversationRepository.insert(
                conversation_id="previous",
                user_id=account,
                device_id=device,
                history_scope=None if legacy else history_scope(),
                user_text=text,
                agent_id="general-agent",
                response_text=f"answer {text}",
            )
        session_id = await MemoryRepository.upsert_session("previous", effective, text, "en", "ha", row_id)
        turn_id = await MemoryRepository.insert_turn_ref(session_id, row_id, effective, row_id)
        store.search_async.return_value.append((turn_id, 0.01 * row_id))

    return service, add


async def test_shared_account_filters_hits_and_continuations_before_ranking(recall):
    service, add = recall
    await add("different speaker", "kitchen", 2)
    await add("unidentified", "kitchen", None)
    await add("other account", "kitchen", 1, account="other")
    await add("unattributed", "kitchen", None, legacy=True)
    await add("other personalization", "kitchen", 1, effective="other")
    await add("own room", "kitchen", 1)
    await add("own other room", "office", 1)
    identity = ConversationIdentity(user_id="shared")
    identity.speaker_profile_id = 1
    with conversation_device("kitchen"), conversation_identity(identity):
        matches = await service.search("remember", "shared")
    assert [match.matched_text for match in matches] == ["own room"]
    assert [turn["user_text"] for turn in matches[0].continuation_turns] == ["own room", "own other room"]
    assert matches[0].snippet_turns == [{"user_text": "own room", "response_text": "answer own room"}]


@pytest.mark.parametrize("account", [None, "shared"])
async def test_unidentified_voice_recall_stays_on_its_device(recall, account):
    service, add = recall
    await add("private", "kitchen", 2, account=account, effective=account)
    await add("another room", "office", None, account=account, effective=account)
    await add("legacy", "kitchen", None, account=account, effective=account, legacy=True)
    await add("chat", None, None, account=account, effective=account)
    await add("local", "kitchen", None, account=account, effective=account)
    with conversation_device("kitchen"), conversation_identity(ConversationIdentity(user_id=account)):
        matches = await service.search("remember", account)
    assert [match.matched_text for match in matches] == ["local"]
    assert [turn["user_text"] for turn in matches[0].continuation_turns] == ["local"]


async def test_account_recall_without_device_keeps_only_own_chat_rows(recall):
    service, add = recall
    await add("shared satellite", "kitchen", None)
    await add("private voice", None, 1)
    await add("legacy satellite", "office", None, legacy=True)
    await add("legacy chat", None, None, legacy=True)
    await add("new chat", None, None)
    with conversation_identity(ConversationIdentity(user_id="shared")):
        matches = await service.search("remember", "shared")
    assert [match.matched_text for match in matches] == ["legacy chat"]
    assert [turn["user_text"] for turn in matches[0].continuation_turns] == ["legacy chat", "new chat"]


async def test_unbound_user_lookup_and_explicit_global_mode(recall, monkeypatch):
    service, add = recall
    await add("other account", "office", 2, account="other", effective="other")
    await add("shared account", "office", 1)
    assert [match.matched_text for match in await service.search("remember", "shared")] == ["shared account"]
    original = SettingsRepository.get_value

    async def global_scope(key, default=None):
        return "global" if key == "memory.scope" else await original(key, default)

    monkeypatch.setattr(SettingsRepository, "get_value", global_scope)
    with conversation_device("kitchen"), conversation_identity(ConversationIdentity(user_id="shared")):
        matches = await service.search("remember", "shared")
    assert [match.matched_text for match in matches] == ["other account"]
    assert [turn["user_text"] for turn in matches[0].continuation_turns] == ["other account", "shared account"]
