"""Concurrent entity registry reads share work without reviving invalidated data."""

import asyncio
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import pytest

from app.ha_client.rest import HARestClient
from app.ha_client.websocket import HAWebSocketClient, parse_entity_registry_rows

SATELLITE = "assist_satellite.study"
HIDDEN = "media_player.hidden"


def _registry(device):
    return parse_entity_registry_rows(
        [{"entity_id": SATELLITE, "device_id": device}, {"entity_id": HIDDEN, "hidden_by": "user"}]
    )


@pytest.fixture
def registry_client():
    client = HARestClient()
    ws = Mock(spec=HAWebSocketClient)
    ws.is_connected.return_value = True
    ws.get_entity_registry = AsyncMock()
    client.set_state_observer(ws)
    return client, ws.get_entity_registry


@asynccontextmanager
async def _overlapping_reads(client, fetch, response):
    started = asyncio.Event()
    second_waiting = asyncio.Event()
    release = asyncio.Event()

    async def blocked_fetch():
        started.set()
        await release.wait()
        return response

    async def read_hidden():
        second_waiting.set()
        return await client.get_hidden_entity_ids()

    fetch.side_effect = blocked_fetch
    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
        first = tasks.create_task(client.get_entity_registry())
        await started.wait()
        second = tasks.create_task(read_hidden())
        await second_waiting.wait()
        try:
            yield first, second
        finally:
            release.set()


async def test_cold_and_expired_registry_reads_share_one_request(registry_client):
    client, fetch = registry_client
    initial = _registry("first")
    async with _overlapping_reads(client, fetch, initial) as (registry, hidden):
        assert client.cached_device_id_for_entity(SATELLITE) is None
    assert registry.result() == initial
    assert hidden.result() == {HIDDEN}
    assert client.cached_device_id_for_entity(SATELLITE) == "first"
    assert await client.get_hidden_entity_ids() == {HIDDEN}
    assert await client.get_entity_registry() == initial
    fetch.assert_awaited_once()

    with patch("app.ha_client.rest.time") as clock:
        clock.monotonic.return_value = time.monotonic() + client._registry_cache_ttl_sec + 1
        refreshed = _registry("second")
        async with _overlapping_reads(client, fetch, refreshed) as (registry, hidden):
            assert client.cached_device_id_for_entity(SATELLITE) is None
        assert registry.result() == refreshed
        assert hidden.result() == {HIDDEN}
        assert client.cached_device_id_for_entity(SATELLITE) == "second"
        assert fetch.await_count == 2


async def test_cancelling_first_waiter_preserves_another_read(registry_client):
    client, fetch = registry_client
    current = _registry("current")
    async with _overlapping_reads(client, fetch, current) as (registry, hidden):
        registry.cancel()
        with pytest.raises(asyncio.CancelledError):
            await registry
    assert hidden.result() == {HIDDEN}
    assert await client.get_entity_registry() == current
    fetch.assert_awaited_once()


async def test_cancelling_last_waiter_releases_work_and_allows_retry(registry_client):
    client, fetch = registry_client
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def stalled_fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    fetch.side_effect = stalled_fetch
    async with asyncio.timeout(2):
        waiter = asyncio.create_task(client.get_hidden_entity_ids())
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        await cancelled.wait()
        assert client.cached_device_id_for_entity(SATELLITE) is None
        fetch.side_effect = None
        fetch.return_value = _registry("retry")
        assert await client.get_hidden_entity_ids() == {HIDDEN}
        assert client.cached_device_id_for_entity(SATELLITE) == "retry"
        assert fetch.await_count == 2


async def test_clear_while_reading_prevents_stale_return_and_cache_overwrite(registry_client):
    client, fetch = registry_client
    started = asyncio.Event()
    release = asyncio.Event()
    current = _registry("current")

    async def delayed_fetch():
        started.set()
        await release.wait()
        return _registry("stale")

    fetch.side_effect = delayed_fetch
    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
        old = tasks.create_task(client.get_entity_registry())
        await started.wait()
        client.clear_area_registry_cache()
        fetch.side_effect = None
        fetch.return_value = current
        assert await client.get_entity_registry() == current
        release.set()

    assert old.result() == current
    assert client.cached_device_id_for_entity(SATELLITE) == "current"
    assert await client.get_entity_registry() == current
    assert fetch.await_count == 2


async def test_failed_shared_refresh_preserves_fallback_but_does_not_warm_cache(registry_client):
    client, fetch = registry_client
    previous = _registry("previous")
    fetch.return_value = previous
    assert await client.get_entity_registry() == previous
    client.clear_area_registry_cache()
    assert client.cached_device_id_for_entity(SATELLITE) is None

    async with _overlapping_reads(client, fetch, None) as (registry, hidden):
        assert client.cached_entities_for_device("previous") is None
    assert registry.result() == previous
    assert hidden.result() == {HIDDEN}
    assert fetch.await_count == 2
    assert client.cached_device_id_for_entity(SATELLITE) is None
    assert client.cached_entities_for_device("previous") is None

    fetch.side_effect = None
    fetch.return_value = _registry("recovered")
    assert await client.get_hidden_entity_ids() == {HIDDEN}
    assert client.cached_device_id_for_entity(SATELLITE) == "recovered"
    assert fetch.await_count == 3
