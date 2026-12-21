"""Concurrent Show turns share a public HA session and an action cache."""

import asyncio
from contextlib import closing
from unittest.mock import AsyncMock, patch

import pytest

from app.agents.cache_orchestrator import CacheOrchestrator
from app.agents.conversation_scope import conversation_device, current_device_id
from app.agents.orchestrator import OrchestratorAgent
from app.cache.cache_manager import CacheManager
from app.cache.sqlite_cache_store import SqliteCacheStore
from app.models.agent import AgentCard, IngressTask, TaskContext

CID = "shared-ha-session"
TEXT = "turn on the light"


async def _stream(orch, room, cid=CID, *, text=TEXT, speech=None):
    task = IngressTask(
        description=text,
        conversation_id=cid,
        context=TaskContext(language="en", device_id=f"show-{room}", area_id=room, area_name=room.title()),
    )
    frames = [frame async for frame in orch.handle_task_stream(task)]
    assert current_device_id() is None
    assert [frame for frame in frames if frame.get("done")] == [frames[-1]]
    assert frames[-1]["conversation_id"] == cid
    assert "".join(frame.get("token", "") for frame in frames) == (speech or f"{room.title()} light is on.")


@pytest.mark.integration
@pytest.mark.parametrize("warm", [False, True], ids=["both-live", "kitchen-cached"])
async def test_two_shows_share_a_session_without_sharing_local_actions(tmp_path, db_repository, warm):
    registry = AsyncMock()
    registry.list_agents.return_value = [
        AgentCard(agent_id="light-agent", name="Light Agent", description="", skills=["light"]),
    ]
    dispatcher = AsyncMock()
    barrier = asyncio.Barrier(2)
    executed = []
    replayed = []

    async def replay(command):
        await barrier.wait()
        replayed.append((current_device_id(), command.entity_id))
        return {"success": True, "entity_id": command.entity_id, "action": "turn_on"}

    async def dispatch(request):
        task = request.params["task"]
        ctx = task.context
        if task.conversation_id == CID:
            await barrier.wait()
        room = ctx.area_id
        executed.append((current_device_id(), ctx.device_id, f"light.{room}"))
        yield {
            "token": f"{room.title()} light is on.",
            "done": True,
            "action_executed": {"success": True, "action": "turn_on", "entity_id": f"light.{room}", "service_data": {}},
        }

    dispatcher.dispatch_stream = dispatch
    with (
        closing(SqliteCacheStore(str(tmp_path / "cache.db"))) as store,
        patch("app.agents.conversation_manager.get_memory_service", return_value=None),
        patch("app.agents.orchestrator.track_request", new_callable=AsyncMock),
        patch("app.cache.cache_manager.track_cache_event_background"),
        patch.object(CacheOrchestrator, "execute_cached_action", new=AsyncMock(side_effect=replay)),
        patch.object(CacheOrchestrator, "cached_action_is_still_visible", return_value=True) as visible,
        patch("app.llm.client.complete", new=AsyncMock(return_value="light-agent (95%): Turn on the light")),
    ):
        cache = CacheManager(store)
        cache._action_cache._enabled = True
        orch = OrchestratorAgent(dispatcher=dispatcher, registry=registry, cache_manager=cache)
        rooms = ("kitchen", "lounge")
        if warm:
            await _stream(orch, "kitchen", cid="warm-up")
            executed.clear()
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            for room in rooms:
                group.create_task(_stream(orch, room))
        live = ("lounge",) if warm else rooms
        assert sorted(executed) == [(f"show-{room}", f"show-{room}", f"light.{room}") for room in live]
        assert replayed == ([("show-kitchen", "light.kitchen")] if warm else [])
        if warm:
            visible.assert_awaited_once_with("light-agent", "light.kitchen")
        for room in rooms:
            with conversation_device(f"show-{room}"):
                turns = await orch._conversation_manager.get_turns(CID)
                assert [turn["content"] for turn in turns] == [TEXT, f"{room.title()} light is on."]
                hints = await orch._conversation_manager.get_last_entities(CID)
                assert [entity["entity_id"] for entity in hints] == [f"light.{room}"]


@pytest.mark.integration
async def test_music_and_volume_turns_overlap_during_classification(db_repository):
    registry = AsyncMock()
    registry.list_agents.return_value = [
        AgentCard(agent_id=f"{name}-agent", name=name, description="", skills=[name]) for name in ("music", "media")
    ]
    dispatches = []
    barrier = asyncio.Barrier(2)
    classifications = {
        "show-kitchen": "music-agent (95%): Play jazz",
        "show-lounge": "media-agent (95%): Turn the volume up",
    }

    async def classify(*args, **kwargs):
        await barrier.wait()
        return classifications[current_device_id()]

    async def dispatch(request):
        ctx = request.params["task"].context
        agent = request.params["agent_id"]
        dispatches.append((current_device_id(), ctx.device_id, ctx.area_id, agent))
        yield {"token": {"music-agent": "Playing jazz.", "media-agent": "Volume raised."}[agent], "done": True}

    dispatcher = AsyncMock()
    dispatcher.dispatch_stream = dispatch
    orch = OrchestratorAgent(dispatcher=dispatcher, registry=registry, cache_manager=None)
    with (
        patch("app.agents.conversation_manager.get_memory_service", return_value=None),
        patch("app.agents.orchestrator.track_request", new_callable=AsyncMock),
        patch("app.llm.client.complete", new=AsyncMock(side_effect=classify)),
    ):
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(_stream(orch, "kitchen", text="Play jazz", speech="Playing jazz."))
            group.create_task(_stream(orch, "lounge", text="Turn the volume up", speech="Volume raised."))
    assert sorted(dispatches) == [
        ("show-kitchen", "show-kitchen", "kitchen", "music-agent"),
        ("show-lounge", "show-lounge", "lounge", "media-agent"),
    ]
