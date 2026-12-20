"""Device-dependent player selection must run before replaying a media action."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.cache_orchestrator import CacheOrchestrator
from app.cache.cache_manager import ActionReplayRejected, CacheManager
from app.models.cache import ActionCacheEntry, CachedAction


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


@pytest.mark.asyncio
async def test_queue_transfer_is_never_action_cached():
    manager = AsyncMock()
    cache = CacheOrchestrator(cache_manager=manager, ha_client=Mock())
    cache._get_bool_setting_impl = AsyncMock(return_value=True)
    action = {
        "action": "transfer_queue",
        "entity_id": "media_player.office",
        "executed_command": {
            "domain": "music_assistant",
            "service": "transfer_queue",
            "entity_id": "media_player.office",
            "service_data": {"source_player": "media_player.kitchen"},
        },
        "success": True,
        "cacheable": False,
    }

    stored, _ = await cache.store_after_dispatch(
        user_text="Move music from kitchen to office",
        language="en",
        target_agent="music-agent",
        condensed_task="Transfer the kitchen queue to the office",
        confidence=1.0,
        speech="Moved the music.",
        action_executed=action,
        has_error=False,
    )

    assert not stored
    manager.store_action_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_imported_queue_transfer_is_invalidated_before_replay():
    manager = CacheManager(Mock())
    entry = ActionCacheEntry(
        query_text="Move the music here",
        language="en",
        agent_id="music-agent",
        response_text="Moved the music.",
        cached_action=CachedAction(
            service="music_assistant/transfer_queue",
            entity_id="media_player.office",
            service_data={"source_player": "media_player.kitchen"},
        ),
    )
    manager.action_cache.lookup_with_id = Mock(return_value=("row", entry, 1.0))
    manager.action_cache.invalidate_by_entry_id = Mock()
    execute = AsyncMock(return_value={"success": True})

    result = await manager.try_replay_action(
        query_text=entry.query_text, check_visibility=AsyncMock(return_value=True), execute_cached_action=execute
    )

    execute.assert_not_awaited()
    assert isinstance(result, ActionReplayRejected)
    assert result.reason == "invalid_command"
    manager.action_cache.invalidate_by_entry_id.assert_called_once_with("row")


@pytest.mark.parametrize(
    ("service", "data"),
    [("join", {"group_members": ["media_player.kitchen"]}), ("unjoin", {})],
)
@pytest.mark.asyncio
async def test_player_group_changes_skip_storage_and_reject_imported_rows_without_a_satellite(service, data):
    manager = CacheManager(Mock())
    entry = ActionCacheEntry(
        query_text="Change the office group",
        language="en",
        agent_id="music-agent",
        response_text="Updated the group.",
        cached_action=CachedAction(
            service=f"media_player/{service}", entity_id="media_player.office", service_data=data
        ),
    )
    manager.action_cache.store = Mock()
    await manager.store_action_async(entry)
    manager.action_cache.store.assert_not_called()

    manager.action_cache.lookup_with_id = Mock(return_value=("row", entry, 1.0))
    manager.action_cache.invalidate_by_entry_id = Mock()
    execute = AsyncMock(return_value={"success": True})
    result = await manager.try_replay_action(
        query_text=entry.query_text, check_visibility=AsyncMock(return_value=True), execute_cached_action=execute
    )

    execute.assert_not_awaited()
    assert isinstance(result, ActionReplayRejected)
    assert result.reason == "invalid_command"
    manager.action_cache.invalidate_by_entry_id.assert_called_once_with("row")
