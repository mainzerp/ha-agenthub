"""PERF-07: independent HA satellite streams over the conversation WebSocket."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from app.api.routes import conversation


async def _run_socket(app, room, text):
    """Send one turn, then disconnect on the server's next read to capture all frames."""
    scope = {
        "type": "websocket",
        "path": "/ws/conversation",
        "client": ("192.0.2.1", 40001 if room == "kitchen" else 40002),
        "headers": [],
        "query_string": b"",
    }
    payload = {"device_id": f"show-{room}", "area_id": room, "conversation_id": "shared", "text": text}
    incoming = asyncio.Queue()
    incoming.put_nowait({"type": "websocket.connect"})
    incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(payload)})
    incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
    frames = []

    async def send(message):
        if message["type"] != "websocket.accept":
            assert message["type"] == "websocket.send"
            frames.append(json.loads(message["text"]))

    await app(scope, incoming.get, send)
    assert frames and frames[-1]["error"] is None
    return frames


@pytest.fixture
def app(monkeypatch):
    app = FastAPI()
    app.include_router(conversation.router)
    app.dependency_overrides[conversation.require_api_key_ws] = lambda: "bridge"
    monkeypatch.setattr(conversation, "load_wake_words", AsyncMock(return_value=[]))
    return app


@pytest.mark.asyncio
async def test_two_satellites_finish_independently_on_shared_conversation(app, monkeypatch):
    monkeypatch.setattr(conversation.SpanCollector, "flush", AsyncMock())
    stalled = asyncio.Event()
    resume = asyncio.Event()
    origins = []

    async def dispatch_stream(request):
        task = request.params["task"]
        origins.append((task.context.device_id, task.context.area_id, task.conversation_id, task.description))
        kitchen = task.context.device_id == "show-kitchen"
        yield {"token": "Would you like " if kitchen else "The lights are off."}
        if kitchen:
            stalled.set()
            await resume.wait()
            yield {"token": "more details?"}
        yield {"done": True, "conversation_id": task.conversation_id, "voice_followup": kitchen}
        # A late chunk from a draining dispatcher must never become a second reply.
        yield {"token": "late", "done": True}

    monkeypatch.setattr(conversation, "_dispatcher", SimpleNamespace(dispatch_stream=dispatch_stream))
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        slow = group.create_task(_run_socket(app, "kitchen", "Explain eclipses"))
        await stalled.wait()
        fast = await _run_socket(app, "lounge", "Turn off the lights")
        assert not slow.done()
        resume.set()
    kitchen = slow.result()
    assert origins == [
        ("show-kitchen", "kitchen", "shared", "Explain eclipses"),
        ("show-lounge", "lounge", "shared", "Turn off the lights"),
    ]
    assert [(f["token"], f["done"]) for f in kitchen] == [
        ("Would you like ", False),
        ("more details?", False),
        ("", True),
    ]
    assert [(f["token"], f["done"]) for f in fast] == [("The lights are off.", False), ("", True)]
    assert kitchen[-1]["voice_followup"] is True
    assert fast[-1]["voice_followup"] is False
    assert kitchen[-1]["trace_id"] != fast[-1]["trace_id"]
    for terminal in (kitchen[-1], fast[-1]):
        assert terminal["conversation_id"] == "shared"
        assert terminal["trace_id"]
        assert terminal["timings"]["first_frame_ms"] <= terminal["timings"]["total_ms"]


@pytest.mark.integration
async def test_identical_commands_reach_both_lights_through_real_dispatch(app, monkeypatch, tmp_path):
    from app.agents.conversation_scope import current_device_id
    from app.api.routes.traces_api import get_trace_detail
    from tests.scenarios import runner
    from tests.scenarios.types import Expected, LlmReplies, Preconditions, Scenario, ScenarioContext

    rooms = ("kitchen", "lounge")
    states = [
        {"entity_id": f"light.{room}", "state": "off", "attributes": {"friendly_name": f"{room.title()} Light"}}
        for room in rooms
    ]
    monkeypatch.setattr(runner, "load_snapshot", lambda _: {"states": states, "config": {}})
    scenario = Scenario(
        id="parallel-lights",
        agent="light-agent",
        description="Concurrent local commands",
        snapshot="parallel-lights",
        language="en",
        request_text="Turn on the light",
        context=ScenarioContext(source="ha"),
        preconditions=Preconditions(),
        llm=LlmReplies(),
        expected=Expected(),
    )
    # Keep short-utterance language detection from spawning a localization call
    # that would join the classifier barrier instead of the other Show.
    monkeypatch.setattr("app.agents.orchestrator.detect_user_language", lambda *_: scenario.language)
    # Contention binds the visibility lock to this test's event loop. Keep it
    # shared by both requests and separate from earlier and later test loops.
    monkeypatch.setattr("app.entity.visibility._rules_cache_lock", asyncio.Lock())
    both_classifying = asyncio.Barrier(2)

    async def complete(agent_id, messages, **kwargs):
        if agent_id == "orchestrator":
            await both_classifying.wait()
            return "light-agent (95%): Turn on the light"
        assert agent_id == "light-agent"
        room = current_device_id().removeprefix("show-")
        command = {"action": "turn_on", "entity": f"{room.title()} Light", "parameters": {}}
        return f"```json\n{json.dumps(command)}\n```"

    db_path = tmp_path / "satellites.db"
    async with runner._temp_db(db_path):
        handles = await runner.build_pipeline(scenario, db_path)
        await handles.registry.register(handles.orchestrator)
        monkeypatch.setattr(conversation, "_dispatcher", handles.dispatcher)
        monkeypatch.setattr("app.llm.client.complete", complete)
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            requests = {room: group.create_task(_run_socket(app, room, scenario.request_text)) for room in rooms}
        calls = sorted((call.domain, call.service, call.entity_id) for call in handles.ha_client.calls)
        assert calls == [("light", "turn_on", f"light.{room}") for room in rooms]
        for room, request in requests.items():
            frames = request.result()
            assert [frame for frame in frames if frame["done"]] == [frames[-1]]
            assert frames[-1]["action_executed"]["entity_id"] == f"light.{room}"
            assert room.title() in "".join(frame["token"] for frame in frames)
            trace = await get_trace_detail(frames[-1]["trace_id"])
            assert trace["device_id"] == f"show-{room}"
            assert trace["area_id"] == room
            assert trace["action_targets"] == [{"entity_id": f"light.{room}", "action": "turn_on", "success": True}]
