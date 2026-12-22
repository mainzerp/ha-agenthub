"""Exercise visual responses through real A2A dispatch and both speech finalizers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.a2a.dispatcher import Dispatcher
from app.a2a.registry import AgentRegistry
from app.a2a.transport import InProcessTransport
from app.agents.actionable import ClimateAgent
from app.agents.orchestrator import OrchestratorAgent
from app.models.agent import ActionExecuted, AgentError, AgentErrorCode, TaskContext, TaskResult
from tests.helpers import make_ingress_task

DEVICE = "a" * 32
CONVERSATION = "weather-turn"
SPEECH = "Expect sunshine tomorrow."
FORECAST = {
    "kind": "weather_forecast",
    "entity_id": "weather.home",
    "forecast_type": "daily",
    "periods": [{"datetime": "2026-12-22", "condition": "sunny", "temperature": 21}],
}


@pytest.fixture
async def pipeline(monkeypatch):
    monkeypatch.setattr("app.llm.client.complete", AsyncMock(return_value="climate-agent (95%): Forecast for tomorrow"))
    monkeypatch.setattr("app.agents.orchestrator.track_request", AsyncMock())
    monkeypatch.setattr(
        "app.agents.orchestrator.SettingsRepository.get_value", AsyncMock(side_effect=lambda k, d=None: d)
    )
    registry = AgentRegistry()
    climate = ClimateAgent()
    result = TaskResult(
        speech=SPEECH,
        action_executed=ActionExecuted(action="query_weather_forecast", entity_id="weather.home", cacheable=False),
        metadata={"visual_response": FORECAST},
    )
    monkeypatch.setattr(climate, "handle_task", AsyncMock(return_value=result))
    await registry.register(climate)
    adapter = SimpleNamespace(show=AsyncMock())
    orchestrator = OrchestratorAgent(
        Dispatcher(registry, InProcessTransport(registry)), registry=registry, display_adapter=adapter
    )
    monkeypatch.setattr(orchestrator, "_store_turn", AsyncMock())
    return orchestrator, result, adapter


async def _run(orchestrator, stream, *, device_id=DEVICE, source="ha"):
    task = make_ingress_task(
        description="What is the forecast for tomorrow?",
        context=TaskContext(source=source, device_id=device_id, area_id="kitchen", language="en"),
        conversation_id=CONVERSATION,
    )
    if stream:
        chunks = [chunk async for chunk in orchestrator.handle_task_stream(task)]
        assert [chunk["done"] for chunk in chunks].count(True) == 1
        speech = chunks[-1].get("mediated_speech") or "".join(chunk.get("token", "") for chunk in chunks)
        public = chunks
    else:
        public = await orchestrator.handle_task(task)
        speech = public["speech"]
    assert speech == SPEECH
    assert "visual_response" not in repr(public)
    assert "2026-12-22" not in repr(public)
    return public


@pytest.mark.parametrize("stream", [False, True])
async def test_forecast_does_not_block_or_change_speech(pipeline, stream):
    orchestrator, result, adapter = pipeline
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def delayed_show(**kwargs):
        started.set()
        await release.wait()
        finished.set()

    adapter.show.side_effect = delayed_show
    try:
        public = await asyncio.wait_for(_run(orchestrator, stream), timeout=3)
        await asyncio.wait_for(started.wait(), timeout=1)
        assert not finished.is_set()
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), timeout=1)
    adapter.show.assert_awaited_once()
    args = adapter.show.await_args.kwargs
    assert args["device_id"] == DEVICE
    assert args["conversation_id"] == CONVERSATION
    assert args["visual"].model_dump(mode="json", exclude_none=True) == FORECAST

    result.metadata.clear()
    assert await _run(orchestrator, stream) == public
    await asyncio.sleep(0)
    adapter.show.assert_awaited_once()


@pytest.mark.parametrize("stream", [False, True])
async def test_failed_adapter_and_absent_adapter_preserve_identical_spoken_result(pipeline, stream):
    orchestrator, _, adapter = pipeline
    orchestrator._display_adapter = None
    baseline = await _run(orchestrator, stream)
    orchestrator._display_adapter = adapter
    attempted = asyncio.Event()

    async def unavailable(**kwargs):
        attempted.set()
        raise OSError("Display disconnected")

    adapter.show.side_effect = unavailable
    assert await _run(orchestrator, stream) == baseline
    await asyncio.wait_for(attempted.wait(), timeout=1)
    adapter.show.assert_awaited_once()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "case", ["missing_origin", "broadcast", "wrong_source", "failed_action", "agent_error", "invalid_payload"]
)
async def test_forecast_suppressed_without_valid_origin_and_success(pipeline, stream, case):
    orchestrator, result, adapter = pipeline
    if case == "failed_action":
        result.action_executed.success = False
    elif case == "agent_error":
        result.error = AgentError(code=AgentErrorCode.ACTION_FAILED, message=SPEECH)
    elif case == "invalid_payload":
        result.metadata["visual_response"] = {**FORECAST, "device_id": "b" * 32}
    await _run(
        orchestrator,
        stream,
        device_id={"missing_origin": None, "broadcast": "all"}.get(case, DEVICE),
        source="chat" if case == "wrong_source" else "ha",
    )
    await asyncio.sleep(0)
    adapter.show.assert_not_called()
