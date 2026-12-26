"""Origin isolation across HA transports with one shared public conversation ID."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.conversation_manager import ConversationManager
from app.agents.conversation_scope import conversation_device, current_device_id
from app.agents.orchestrator import OrchestratorAgent
from app.models.agent import IngressTask, TaskContext

CID = "shared-session"


def _turn(device_id):
    return IngressTask(
        conversation_id=CID, description="answer", context=TaskContext(area_id="hall", device_id=device_id)
    )


@pytest.mark.integration
async def test_history_and_entity_hints_survive_restart_per_device(db_repository):
    manager = ConversationManager()
    with patch("app.agents.conversation_manager.get_memory_service", return_value=None):
        for device in ("left", "right", None):
            with conversation_device(device):
                label = device or "browser"
                await manager.store_turn(
                    CID, label, "OK", resolved_entities=[{"entity_id": f"light.{label}", "friendly_name": label}]
                )
    for reader in (manager, ConversationManager()):
        for device in (None, "right", "left"):
            with conversation_device(device):
                label = device or "browser"
                assert [t["content"] for t in await reader.get_turns(CID)] == [label, "OK"]
                assert [e["entity_id"] for e in await reader.get_last_entities(CID)] == [f"light.{label}"]
        with conversation_device("another"):
            assert await reader.get_turns(CID) == []
            assert await reader.get_last_entities(CID) == []


def test_noise_restore_and_speaker_change_do_not_touch_another_device():
    manager = ConversationManager()
    for device in ("left", "right"):
        with conversation_device(device):
            choices = (f"{device} desk", f"{device} wall")
            manager.set_pending_question(CID, f"{device}?", f"{device}-agent", choices=choices)
            assert manager.pop_pending_question(CID)["question"] == f"{device}?"
            assert manager.popped_pending_choices(CID, f"{device}?") == choices
            assert not manager.popped_pending_choices(CID, "Another question?")
    with conversation_device("right"):
        manager.forget_popped_pending(CID)
        assert not manager.popped_pending_choices(CID, "right?")
    with conversation_device("left"):
        assert manager.popped_pending_agent(CID) == "left-agent"
        manager.restore_pending_question(CID)
    with conversation_device("right"):
        manager.restore_pending_question(CID)
        assert not manager.has_pending_question(CID)
    assert not manager.has_pending_question(CID)
    with conversation_device("left"):
        assert manager.pop_pending_question(CID)["question"] == "left?"
        assert manager.popped_pending_choices(CID, "left?") == ("left desk", "left wall")
        assert manager.pop_pending_question(CID) is None
        assert not manager.popped_pending_choices(CID, "left?")


async def test_stream_and_non_stream_turns_share_only_their_own_question():
    manager = ConversationManager()
    orch = MagicMock()
    orch._conversation_manager = manager
    orch._get_turns = AsyncMock(return_value=[])
    orch._resolve_language = AsyncMock(return_value="en")
    orch._is_background_turn.return_value = False
    orch._pipeline_resolve_conversation_id = lambda task: (task.conversation_id, "en")
    barrier = asyncio.Barrier(2)

    async def ask(task, **kwargs):
        manager.set_pending_question(task.conversation_id, f"{task.context.device_id}?", "light-agent")
        await barrier.wait()
        return {"conversation_id": task.conversation_id}

    async def answer(task):
        try:
            yield {"token": "..."}
            cid, _, _ = await OrchestratorAgent._pipeline_resolve_conversation_and_language(orch, task)
            yield {"done": True, "conversation_id": cid, "question": task.context.pending_question}
        finally:
            assert current_device_id() == task.context.device_id

    orch._handle_task_impl = ask
    orch._handle_task_stream_impl = answer
    manager.get_last_entities = AsyncMock(return_value=[])
    turns = [OrchestratorAgent._run_pipeline(orch, _turn(device), streaming=False) for device in ("left", "right")]
    results = await asyncio.wait_for(asyncio.gather(*(anext(turn) for turn in turns)), timeout=5)
    assert all(result["payload"]["conversation_id"] == CID for result in results)
    for turn in turns:
        await turn.aclose()
    streams = [OrchestratorAgent._run_pipeline(orch, _turn(device), streaming=True) for device in ("left", "right")]
    with conversation_device("caller"):
        for stream in streams:
            assert await anext(stream) == {"token": "..."}
            assert current_device_id() == "caller"
        for stream, device in zip(streams, ("left", "right"), strict=True):
            assert await anext(stream) == {"done": True, "conversation_id": CID, "question": f"{device}?"}
            await stream.aclose()
            assert current_device_id() == "caller"
    assert current_device_id() is None
