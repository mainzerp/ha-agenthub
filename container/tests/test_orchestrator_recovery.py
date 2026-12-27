"""Preserve requester context, follow-up decisions and cancellation on degraded turns."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import orchestrator as orch
from app.models.agent import TaskContext
from tests.helpers import make_ingress_task


@pytest.fixture
def agent():
    return orch.OrchestratorAgent(dispatcher=AsyncMock(), registry=AsyncMock())


@pytest.fixture
def task():
    return make_ingress_task(context=TaskContext(source="ha", user_id="requester", language="en"))


async def test_person_directory_outage_never_changes_the_authenticated_user(task, monkeypatch):
    directory = Mock()
    directory.lookup_cached.side_effect = OSError
    monkeypatch.setattr(orch, "get_person_directory", lambda: directory)
    trace = Mock()
    orch._attach_cached_requester_person(task, object(), trace)
    lookup = asyncio.create_task(AsyncMock(side_effect=OSError)())
    await orch._attach_requester_person(task, lookup, trace)
    assert task.context.user_id == "requester"
    assert task.context.requester_name is None and task.context.requester_person is None
    assert not trace.mock_calls


@pytest.mark.parametrize("cancel", [True, False])
async def test_abandoned_search_closes_span_after_failure_or_cancellation(task, cancel):
    future = asyncio.get_running_loop().create_future()
    service = SimpleNamespace(wait_config=AsyncMock(return_value=("best_effort", 100)))
    state = {"resolved": asyncio.Event(), "metadata": {}}
    await orch._resolve_memory_context(task, future, service, state)
    assert not state["resolved"].is_set()
    if cancel:
        future.cancel()
    else:
        future.set_exception(OSError("search failed"))
    await asyncio.wait_for(state["resolved"].wait(), 1)
    assert state["metadata"]["abandoned"] and not state["metadata"]["matches_attached"]
    assert task.context.memory_context is None


async def test_memory_backend_timeout_marks_trace_even_if_search_is_already_done(task):
    service = SimpleNamespace(wait_config=AsyncMock(return_value=("blocking", 100)))
    state = {"resolved": asyncio.Event(), "metadata": {}}
    future = asyncio.get_running_loop().create_future()
    future.set_exception(TimeoutError())
    await orch._resolve_memory_context(task, future, service, state)
    assert state["resolved"].is_set()
    assert state["metadata"] == {"wait_mode": "blocking", "timed_out": True, "matches_attached": False}
    assert task.context.memory_context is None


async def test_unreadable_mediation_settings_restore_safe_defaults(agent, monkeypatch):
    monkeypatch.setattr(orch.SettingsRepository, "get_value", AsyncMock(side_effect=ValueError))
    await agent._load_mediation_config()
    assert agent._mediation_model is None
    assert agent._mediation_temperature == 0.3
    assert agent._mediation_max_tokens == 2048
    assert agent._mediation_reasoning_effort == agent._mediation_merge_reasoning_effort == ""


async def test_stateless_turn_and_invalid_probability_do_not_trigger_followups(task, agent, monkeypatch):
    read = AsyncMock(side_effect=["true", "invalid"])
    monkeypatch.setattr(orch.SettingsRepository, "get_value", read)
    stateless = make_ingress_task(context=TaskContext(source="ai_task"))
    assert not await agent._roll_organic_followup(stateless, has_error=False)
    assert not await agent._roll_organic_followup(task, has_error=True)
    read.assert_not_awaited()
    assert not await agent._roll_organic_followup(task, has_error=False)
    assert read.await_count == 2


async def test_cancelled_turn_does_not_continue_to_followup_or_dispatch(task, agent, monkeypatch):
    monkeypatch.setattr(orch.SettingsRepository, "get_value", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await agent._explicit_cache_language("en")
    agent._calendar_injector = AsyncMock()
    agent._calendar_injector.inject_reminders.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await agent._prepare_mediation_inputs(task, False, "en")
    agent._dispatcher.dispatch.assert_not_awaited()


async def test_trace_storage_errors_do_not_fail_completed_turn_but_cancellation_propagates(agent, monkeypatch):
    trace = SimpleNamespace(trace_id="turn", get_spans=lambda: [])
    write = AsyncMock(side_effect=[OSError(), asyncio.CancelledError()])
    monkeypatch.setattr("app.analytics.tracer.create_trace_summary", write)
    args = (trace, "turn", "question", "answer", "general-agent", 1.0, "question", [], [])
    await agent._create_trace(*args)
    with pytest.raises(asyncio.CancelledError):
        await agent._create_trace(*args)
    assert write.await_count == 2


async def test_send_only_turn_needs_history_and_does_not_send_an_empty_message(agent, task):
    agent._dispatch_single = AsyncMock(return_value=("send-agent", "sent", {"speech": "sent"}))
    args = ([("send-agent", "send this", 1.0)], "send this", "turn")
    _, _, result = await agent._handle_sequential_send(*args, [], None, task.context)
    assert result["error"]["code"] == "parse_error"
    agent._dispatch_single.assert_not_awaited()
    history = [{"role": "assistant", "content": "previous answer"}]
    _, speech, _ = await agent._handle_sequential_send(*args, history, None, task.context)
    assert speech == "sent"
    assert agent._dispatch_single.await_args.args[1].endswith("previous answer")


async def test_content_followup_is_preserved_in_merged_send_result(agent, task):
    agent._dispatch_single = AsyncMock(
        side_effect=[
            ("general-agent", "answer", {"voice_followup": True}),
            ("send-agent", "sent", {"speech": "sent"}),
        ]
    )
    legs = [("general-agent", "question", 1.0), ("send-agent", "send", 1.0)]
    _, _, result = await agent._handle_sequential_send(legs, "send answer", "turn", [], None, task.context)
    assert result == {"speech": "sent", "voice_followup": True}


async def test_missing_background_payload_never_dispatches_a_device_action(agent, task):
    result = await agent._handle_background_turn(task)
    assert result["error"] and not result["speech"]
    agent._dispatcher.dispatch.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "expected"), [({"code": "unavailable"}, "unavailable"), (OSError("offline"), "offline")]
)
async def test_background_stream_ends_with_the_action_and_a_text_error(agent, task, error, expected):
    early = {"_exit_type": "background_turn", "action_executed": {"id": "one"}, "error": error, "speech": "Done"}
    agent._run_pipeline_prelude = AsyncMock(
        return_value=SimpleNamespace(early_exit=early, span_collector=None, conversation_id="turn")
    )
    agent._discard_filler_generation = AsyncMock()
    (frame,) = [item async for item in agent._stream_turn(task, SimpleNamespace(t0=0))]
    assert frame["done"] and frame["sanitized"]
    assert frame["error"] == expected
    assert frame["action_executed"] == {"id": "one"}
    assert frame["mediated_speech"] == "Done"
