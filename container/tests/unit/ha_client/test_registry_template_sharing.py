"""Concurrent HA registry lookups share a request only for the same key and generation."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ha_client.rest import HARestClient
from app.ha_client.websocket import EntityRegistryInfo

pytestmark = pytest.mark.asyncio

_OLD = '[{"id":"room","name":"Old","floor":"Downstairs","labels":["West"]}]'
_NEW = '[{"id":"room","name":"New","floor":"Upstairs","labels":["East"]}]'


async def test_area_lookups_share_one_render_without_blocking_device_registry():
    client = HARestClient()
    started = asyncio.Event()
    release = asyncio.Event()

    async def render(template):
        if template != client.render_template.await_args_list[0].args[0]:
            return "[]"
        started.set()
        await release.wait()
        return _NEW

    client.render_template = AsyncMock(side_effect=render)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        areas = [group.create_task(client.get_area_registry()) for _ in range(4)]
        await started.wait()
        assert await client.get_device_registry() == {}
        release.set()
    assert [task.result() for task in areas] == [{"room": "New"}] * 4
    assert client.render_template.await_count == 2
    assert client.cached_music_areas() == {"room": ("Upstairs", ("East",))}


async def test_late_area_render_cannot_return_or_restore_invalidated_data():
    client = HARestClient()
    started = asyncio.Event()
    release = asyncio.Event()

    async def render(template):
        if not started.is_set():
            started.set()
            await release.wait()
            return _OLD
        return _NEW

    client.render_template = AsyncMock(side_effect=render)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        first = group.create_task(client.get_area_registry())
        await started.wait()
        client.clear_area_registry_cache()
        assert await client.get_area_registry() == {"room": "New"}
        release.set()
    assert first.result() == {"room": "New"}
    assert await client.get_area_registry() == {"room": "New"}
    assert client.cached_music_areas() == {"room": ("Upstairs", ("East",))}
    assert client.render_template.await_count == 2
    client.clear_area_registry_cache()
    client.render_template = AsyncMock(return_value=None)
    assert await client.get_area_registry() == {"room": "New"}
    assert client.cached_music_areas() is None


async def test_overlapping_area_failures_share_fallback_and_next_call_retries():
    client = HARestClient()
    client.render_template = AsyncMock(return_value=_OLD)
    await client.get_area_registry()
    client.clear_area_registry_cache()
    started = asyncio.Event()
    release = asyncio.Event()

    async def fail(template):
        started.set()
        await release.wait()
        return "bad-json"

    client.render_template = AsyncMock(side_effect=fail)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        areas = [group.create_task(client.get_area_registry()) for _ in range(3)]
        await started.wait()
        release.set()
    assert [task.result() for task in areas] == [{"room": "Old"}] * 3
    client.render_template.assert_awaited_once()
    assert client.cached_music_areas() is None
    client.render_template = AsyncMock(return_value=_NEW)
    assert await client.get_area_registry() == {"room": "New"}
    assert client.cached_music_areas() == {"room": ("Upstairs", ("East",))}


async def test_concurrent_aliases_share_both_websocket_reads_with_registry_caller():
    client = HARestClient()
    ws = MagicMock()
    client._state_observer = ws
    ws.is_connected.return_value = True
    started = asyncio.Event()
    release = asyncio.Event()
    registry = EntityRegistryInfo(entity_ids=frozenset({"light.study"}))
    aliases = {"light.study": ["Desk"]}

    async def fetch_registry():
        started.set()
        await release.wait()
        return registry

    ws.get_entity_registry = AsyncMock(side_effect=fetch_registry)
    ws.get_entity_aliases = AsyncMock(return_value=aliases)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        requests = [group.create_task(client.get_entity_aliases()) for _ in range(3)]
        direct = group.create_task(client.get_entity_registry())
        await started.wait()
        release.set()
    assert direct.result() == registry
    assert [task.result() for task in requests] == [aliases] * 3
    ws.get_entity_registry.assert_awaited_once()
    ws.get_entity_aliases.assert_awaited_once()
    assert set(ws.get_entity_aliases.await_args.args[0]) == {"light.study"}
