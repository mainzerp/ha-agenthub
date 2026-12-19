"""Device-dependent player selection must run before replaying a media action."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.cache_orchestrator import CacheOrchestrator
from app.models.cache import CachedAction


@pytest.mark.parametrize(
    ("device_id", "linked", "entity_id", "should_replay"),
    [
        ("voice", ("media_player.local", "assist_satellite.voice"), "media_player.other", False),
        ("voice", ("assist_satellite.voice",), "media_player.other", False),
        ("voice", None, "media_player.other", False),
        ("phone", ("media_player.phone",), "media_player.other", True),
        ("phone", (), "media_player.other", True),
        (None, None, "media_player.other", True),
        ("voice", ("assist_satellite.voice",), "light.desk", True),
    ],
)
@pytest.mark.asyncio
async def test_cached_action_respects_assist_origin(device_id, linked, entity_id, should_replay):
    action = CachedAction(service=f"{entity_id.split('.')[0]}/turn_off", entity_id=entity_id, service_data={})
    execute = AsyncMock(return_value={"success": True})
    hit = SimpleNamespace(similarity=1.0, agent_id="media-agent")

    async def replay(*, execute_cached_action, **kwargs):
        assert kwargs["origin_device_id"] == device_id
        return hit if await execute_cached_action(action) else None

    manager = SimpleNamespace(try_replay_action=replay, try_routing_skip=AsyncMock(return_value=None))
    client = SimpleNamespace(cached_entities_for_device=Mock(return_value=linked))
    cache = CacheOrchestrator(cache_manager=manager, ha_client=client)
    cache._get_bool_setting_impl = AsyncMock(return_value=True)
    task = SimpleNamespace(context=SimpleNamespace(device_id=device_id, area_id="office"))

    outcome, _ = await cache.try_cache_replay(task=task, user_text="turn it off", exec_cached_action=execute)

    if should_replay:
        assert outcome is hit
        execute.assert_awaited_once_with(action)
        manager.try_routing_skip.assert_not_awaited()
    else:
        assert outcome is None
        execute.assert_not_awaited()
        manager.try_routing_skip.assert_awaited_once()
    if device_id and entity_id.startswith("media_player."):
        client.cached_entities_for_device.assert_called_once_with(device_id)
    else:
        client.cached_entities_for_device.assert_not_called()
