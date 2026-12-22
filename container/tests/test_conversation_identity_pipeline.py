"""Per-request identity stays bound during each pipeline step, including early exits."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents import orchestrator
from app.agents.conversation_manager import ConversationManager
from app.agents.conversation_scope import ConversationIdentity, conversation_identity, current_identity
from app.agents.orchestrator import OrchestratorAgent
from app.models.agent import TaskContext
from tests.helpers import make_ingress_task


def _turn(user_id):
    return make_ingress_task("Answer", "shared", TaskContext(source="ha", device_id="show", user_id=user_id))


async def test_interleaved_streams_restore_owner_and_preserve_private_questions():
    manager = ConversationManager()
    orch = MagicMock()
    closed = []

    async def ask(task, **kwargs):
        manager.set_pending_question(task.conversation_id, f"Question for {task.context.user_id}?", "general-agent")
        return {}

    async def answer(task):
        owner = current_identity()
        try:
            yield {"token": "..."}
            assert current_identity() is owner
            question = manager.pop_pending_question(task.conversation_id)
            yield {"done": True, "question": question["question"] if question else None}
        finally:
            assert current_identity() is owner
            closed.append(owner.user_id)

    orch._handle_task_impl = ask
    orch._handle_task_stream_impl = answer
    users = ("account-a", "account-b", None)
    for user in users[:2]:
        async for _ in OrchestratorAgent._run_pipeline(orch, _turn(user), streaming=False):
            pass
    streams = [OrchestratorAgent._run_pipeline(orch, _turn(user), streaming=True) for user in users]
    caller = ConversationIdentity("caller")
    with conversation_identity(caller):
        for stream in streams:
            assert await anext(stream) == {"token": "..."}
            assert current_identity() is caller
        for user, stream in reversed(list(zip(users, streams, strict=True))):
            result = await asyncio.create_task(anext(stream))
            assert result["question"] == (f"Question for {user}?" if user else None)
            await stream.aclose()
            assert current_identity() is caller
    assert closed == list(reversed(users))
    assert current_identity() is None


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("profile_id", [4, None])
async def test_owner_bound_before_approval_and_lookup_cleaned_on_exit(monkeypatch, profile_id, streaming):
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = profile_id
    monkeypatch.setattr(orchestrator, "start_speaker_lookup", MagicMock(return_value=lookup))
    monkeypatch.setattr(orchestrator, "handle_enrollment_turn", AsyncMock(return_value=None))
    observed = []

    async def approve(*args):
        owner = current_identity()
        observed.append((owner.user_id, owner.speaker_profile_id))
        return {"speech": "OK", "routed_to": "general-agent"}

    monkeypatch.setattr(orchestrator, "handle_pending_approval", approve)
    orch = OrchestratorAgent(dispatcher=AsyncMock(), registry=AsyncMock(), cache_manager=MagicMock())
    chunks = [c async for c in orch._run_pipeline(_turn("account"), streaming=streaming)]
    assert chunks[-1]["done"]
    assert observed == [("account", profile_id)]
    lookup.peek_profile_id.assert_awaited_once_with(orchestrator.SPEAKER_SCOPE_WAIT_S)
    lookup.cancel.assert_awaited_once()
    assert current_identity() is None


async def test_cancellation_during_peek_cleans_up_without_checking_approvals(monkeypatch):
    started = asyncio.Event()

    async def wait_for_speaker(_budget):
        started.set()
        await asyncio.Event().wait()

    lookup = AsyncMock()
    lookup.peek_profile_id.side_effect = wait_for_speaker
    monkeypatch.setattr(orchestrator, "start_speaker_lookup", MagicMock(return_value=lookup))
    monkeypatch.setattr(orchestrator, "handle_enrollment_turn", AsyncMock(return_value=None))
    approval = AsyncMock()
    monkeypatch.setattr(orchestrator, "handle_pending_approval", approval)
    orch = OrchestratorAgent(dispatcher=AsyncMock(), registry=AsyncMock(), cache_manager=MagicMock())
    request = asyncio.create_task(orch.handle_task(_turn("account")))
    await asyncio.wait_for(started.wait(), 2)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    lookup.cancel.assert_awaited_once()
    approval.assert_not_awaited()
    assert current_identity() is None
