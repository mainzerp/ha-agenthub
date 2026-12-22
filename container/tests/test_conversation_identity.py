"""Conversation ownership must survive device reuse, interleaving and DB reload."""

from unittest.mock import patch

import pytest

from app.agents.conversation_manager import ConversationManager
from app.agents.conversation_scope import (
    ConversationIdentity,
    conversation_device,
    conversation_identity,
    conversation_key,
    current_identity,
    history_scope,
)
from app.db.repository import ConversationRepository

CID = "same-conversation"
OWNERS = (
    ConversationIdentity("account-a", 1),
    ConversationIdentity("account-a", 2),
    ConversationIdentity("account-a"),
    ConversationIdentity("account-b", 1),
    ConversationIdentity("account-b"),
    ConversationIdentity(None, 1),
    ConversationIdentity(None),
)


@pytest.mark.integration
@pytest.mark.parametrize("device", ["shared-show", None])
async def test_history_and_entity_hints_require_same_owner_on_reload(db_repository, device):
    manager = ConversationManager()
    await ConversationRepository.insert(
        conversation_id=CID,
        device_id=device,
        user_text="legacy private question",
        agent_id="general-agent",
        response_text="legacy private answer",
        action_executed='[{"entity_id":"light.legacy"}]',
        user_id="account-a",
    )
    with conversation_device(device), patch("app.agents.conversation_manager.get_memory_service", return_value=None):
        for i, owner in enumerate(OWNERS):
            with conversation_identity(owner):
                assert await manager.get_turns(CID) == []
                assert await manager.get_last_entities(CID) == []
                await manager.store_turn(
                    CID,
                    f"question {i}",
                    f"answer {i}",
                    user_id=owner.user_id,
                    speaker_profile_id=owner.speaker_profile_id,
                    resolved_entities=[{"entity_id": f"light.lamp_{i}"}],
                )
        for reader in (manager, ConversationManager()):
            for i, owner in enumerate(OWNERS):
                with conversation_identity(ConversationIdentity(owner.user_id, owner.speaker_profile_id)):
                    assert [t["content"] for t in await reader.get_turns(CID)] == [f"question {i}", f"answer {i}"]
                    assert [e["entity_id"] for e in await reader.get_last_entities(CID)] == [f"light.lamp_{i}"]
    assert current_identity() is None


def test_other_speakers_cannot_consume_or_rearm_a_question():
    manager = ConversationManager()
    with conversation_device("shared-show"), conversation_identity(OWNERS[0]):
        manager.set_pending_question(CID, "Which light?", "light-agent")
        for other in OWNERS[1:]:
            with conversation_identity(other):
                assert not manager.has_pending_question(CID)
                assert manager.pop_pending_question(CID) is None
        assert manager.has_pending_question(CID)
        manager.pop_pending_question(CID)
        with conversation_identity(OWNERS[1]):
            manager.restore_pending_question(CID)
            assert not manager.has_pending_question(CID)
        manager.restore_pending_question(CID)
        assert manager.has_pending_question(CID)


def test_caller_supplied_ids_cannot_collide_with_scoped_keys():
    keys, scopes = set(), set()
    for user in (None, "", "None", "a,1", 'a",1]', "a"):
        for speaker in (1, None):
            with conversation_identity(ConversationIdentity(user, speaker)):
                keys.add(conversation_key(CID))
                scopes.add(history_scope())
    assert len(keys) == len(scopes) == 12
