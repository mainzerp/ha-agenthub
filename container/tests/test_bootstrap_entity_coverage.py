"""Exercise entity index recovery and the deferred registry snapshot without a live HA server."""

import asyncio
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, call

import pytest
from fastapi import FastAPI

from app.bootstrap import _entity
from app.cache.vector_store import COLLECTION_ENTITY_INDEX
from app.entity.aliases import AliasResolver
from app.entity.index import INDEX_SCHEMA_VERSION
from app.ha_client.websocket import EntityRegistryInfo

_LIGHT = "light.desk"
_HIDDEN = "light.service"


@pytest.fixture
def snapshot(monkeypatch):
    states = [
        {"entity_id": _LIGHT, "state": "on", "attributes": {"friendly_name": "Office Desk"}},
        {"entity_id": _HIDDEN, "state": "off", "attributes": {"friendly_name": "Service"}},
    ]
    ha = SimpleNamespace(
        get_states=AsyncMock(return_value=states),
        get_entity_registry=AsyncMock(return_value=EntityRegistryInfo()),
        get_area_registry=AsyncMock(return_value={"office": "Office"}),
        get_entity_areas=AsyncMock(return_value={_LIGHT: "office"}),
        get_device_names=AsyncMock(return_value={_LIGHT: "Office"}),
        get_entity_aliases=AsyncMock(return_value={}),
        set_state_observer=Mock(),
    )
    index = SimpleNamespace(
        initial_snapshot_loaded=False,
        mutation_generation=Mock(return_value=12),
        sync_async=AsyncMock(return_value={"added": 1, "updated": 0, "removed": 0, "unchanged": 0}),
        populate_async=AsyncMock(),
    )
    settings = SimpleNamespace(
        get_value=AsyncMock(side_effect={"entity_index.schema_version": str(INDEX_SCHEMA_VERSION)}.get),
        set=AsyncMock(),
    )
    monkeypatch.setattr(_entity, "SettingsRepository", settings)
    monkeypatch.setattr(_entity, "_refresh_device_directory", AsyncMock())
    aliases = AsyncMock(return_value=0)
    monkeypatch.setattr("app.entity.user_aliases.load_user_aliases", aliases)
    app = FastAPI()
    app.state.entity_index = index
    app.state.ha_client = ha
    store = Mock()
    store.count.return_value = 0
    return SimpleNamespace(app=app, index=index, ha=ha, store=store, settings=settings, aliases=aliases)


async def test_prime_is_single_flight_and_can_restart_when_finished(snapshot):
    ctx = snapshot
    args = ctx.app, ctx.ha, ctx.index, ctx.store
    assert await _entity.schedule_entity_index_prime(*args)
    original = ctx.app.state.entity_index_init_task
    assert not await _entity.schedule_entity_index_prime(*args)
    assert ctx.app.state.entity_index_init_task is original
    await original
    ctx.index.populate_async.assert_awaited_once_with(ANY, snapshot_generation=12)
    assert _entity.entity_index_snapshot_loaded(ctx.index)

    ctx.store.count.return_value = 2
    assert await _entity.schedule_entity_index_prime(*args)
    await ctx.app.state.entity_index_init_task
    ctx.index.sync_async.assert_awaited_once_with(ANY, snapshot_generation=12)
    ctx.store.delete_collection.assert_called_once_with(COLLECTION_ENTITY_INDEX)


@pytest.mark.parametrize(
    ("failure", "populate_count", "drops"),
    [("unrelated", 1, 1), ("drop", 1, 2), ("retry", 2, 2)],
)
async def test_prime_failures_do_not_publish_readiness_or_schema(snapshot, failure, populate_count, drops):
    ctx = snapshot
    if failure == "unrelated":
        ctx.index.populate_async.side_effect = RuntimeError("Storage unavailable")
    else:
        ctx.index.populate_async.side_effect = [RuntimeError("Dimension mismatch"), RuntimeError("Retry failed")]
    if failure == "drop":
        ctx.store.delete_collection.side_effect = [None, RuntimeError("Drop failed")]
    await _entity._prime_entity_index(ctx.app, ctx.ha, ctx.index, ctx.store)
    assert ctx.index.populate_async.await_count == populate_count
    assert ctx.store.delete_collection.call_count == drops
    assert not _entity.entity_index_snapshot_loaded(ctx.index)
    ctx.settings.set.assert_not_awaited()
    ctx.aliases.assert_not_awaited()
    ctx.index.populate_async.side_effect = None
    await _entity.resync_entity_index(ctx.app, reason="reconnect")
    assert _entity.entity_index_snapshot_loaded(ctx.index)


async def test_unavailable_vector_metadata_rebuilds_and_optional_write_failures_do_not_block_readiness(snapshot):
    ctx = snapshot
    ctx.store.count.side_effect = RuntimeError("Damaged index")
    ctx.store.delete_collection.side_effect = RuntimeError("Collection already gone")
    ctx.settings.set.side_effect = RuntimeError("Read only")
    ctx.aliases.side_effect = RuntimeError("Alias import failed")
    await _entity._prime_entity_index(ctx.app, ctx.ha, ctx.index, ctx.store)
    ctx.store.delete_collection.assert_called_once_with(COLLECTION_ENTITY_INDEX)
    ctx.index.populate_async.assert_awaited_once()
    assert _entity.entity_index_snapshot_loaded(ctx.index)
    assert ctx.settings.set.await_args_list == [
        call("entity_index.schema_version", str(INDEX_SCHEMA_VERSION)),
        call("entity_index.embedding_model", _entity.DEFAULT_LOCAL_EMBEDDING_MODEL),
    ]
    ctx.aliases.assert_awaited_once()


@pytest.mark.parametrize("with_resolver", [True, False])
async def test_unknown_embedding_settings_do_not_drop_existing_vectors(snapshot, with_resolver):
    ctx = snapshot
    ctx.store.count.return_value = 2
    ctx.index.mutation_generation.side_effect = RuntimeError("Generation unavailable")
    ctx.settings.get_value.side_effect = [
        ValueError("Unknown schema"),
        RuntimeError("No provider"),
        RuntimeError("No model"),
    ]
    ctx.aliases.return_value = 1
    if with_resolver:
        ctx.app.state.alias_resolver = Mock(spec=AliasResolver)
        ctx.app.state.alias_resolver.reload.side_effect = RuntimeError("Read failed")
    await _entity._prime_entity_index(ctx.app, ctx.ha, ctx.index, ctx.store)
    ctx.store.delete_collection.assert_not_called()
    ctx.index.sync_async.assert_awaited_once_with(ANY, snapshot_generation=None)
    ctx.settings.set.assert_awaited_once_with("entity_index.schema_version", str(INDEX_SCHEMA_VERSION))
    if with_resolver:
        ctx.app.state.alias_resolver.reload.assert_awaited_once()
    assert _entity.entity_index_snapshot_loaded(ctx.index)


@pytest.fixture
def observer(snapshot, monkeypatch):
    ctx = snapshot
    ctx.cache = SimpleNamespace(set_entity_index_readiness_probe=Mock(), invalidate_by_entity_id=AsyncMock())
    ctx.ws = SimpleNamespace(
        is_connected=lambda: True, get_entity_registry=AsyncMock(return_value=EntityRegistryInfo())
    )
    ctx.app.state.ws_client = ctx.ws
    ctx.app.state.sync_task = SimpleNamespace(done=lambda: False)
    _entity._store_entity_lookups(ctx.app, {"office": "Office"}, {}, {_LIGHT: "Office"}, {_LIGHT: "office"})
    # Skip only the registry warm-up pause without replacing asyncio.sleep in other modules.
    monkeypatch.setattr(
        _entity,
        "asyncio",
        Mock(wraps=asyncio, Task=asyncio.Task, CancelledError=asyncio.CancelledError, sleep=AsyncMock()),
    )
    return ctx


async def _start_observer(ctx):
    await _entity.setup_entity_observers(ctx.app, "lifespan", ctx.ha, ctx.index, ctx.cache)
    return ctx.app.state.deferred_hidden_sync


async def test_deferred_sync_waits_for_prime_and_replaces_degraded_snapshot(observer):
    ctx = observer
    ready = asyncio.Event()
    ctx.app.state.entity_index_init_task = asyncio.create_task(ready.wait())
    ctx.ws.get_entity_registry.return_value = EntityRegistryInfo(
        hidden_ids=frozenset({_HIDDEN}), user_names={_LIGHT: "Desk"}, entity_categories={_LIGHT: "config"}
    )
    ctx.ha.get_entity_aliases.return_value = {_LIGHT: ["Reading lamp"]}
    task = await _start_observer(ctx)
    await asyncio.sleep(0)
    probe = ctx.cache.set_entity_index_readiness_probe.call_args.args[0]
    assert not probe()
    ctx.ws.get_entity_registry.assert_not_awaited()
    ready.set()
    await task
    ctx.index.sync_async.assert_awaited_once_with(ANY, snapshot_generation=12)
    (entry,) = ctx.index.sync_async.await_args.args[0]
    assert (entry.entity_id, entry.friendly_name, entry.area_name) == (_LIGHT, "Desk", "Office")
    assert entry.aliases == ["Reading lamp"]
    assert entry.entity_category == "config"
    assert ctx.app.state.hidden_entity_ids == {_HIDDEN}
    assert probe()


@pytest.mark.parametrize("failure", ["registry", "alias", "missing", "malformed", "connection"])
async def test_deferred_sync_preserves_previous_aliases_on_failed_reads(observer, failure):
    ctx = observer
    previous = {_LIGHT: ["Reading lamp"]}
    ctx.app.state.entity_lookups["alias"] = previous
    if failure == "registry":
        ctx.ws.get_entity_registry.return_value = None
    elif failure == "missing":
        del ctx.ha.get_entity_aliases
    elif failure == "alias":
        ctx.ha.get_entity_aliases.side_effect = RuntimeError("Alias registry unavailable")
    elif failure == "malformed":
        ctx.ha.get_entity_aliases.return_value = []
    else:
        ctx.ws.get_entity_registry.side_effect = ConnectionError("WebSocket closed")
    if failure in ("alias", "missing", "malformed"):
        ctx.ws.get_entity_registry.return_value = EntityRegistryInfo(hidden_ids=frozenset({_HIDDEN}))
    task = await _start_observer(ctx)
    await task
    if failure in ("alias", "missing", "malformed"):
        (entry,) = ctx.index.sync_async.await_args.args[0]
        assert entry.entity_id == _LIGHT and entry.aliases == previous[_LIGHT]
    else:
        ctx.ha.get_states.assert_not_awaited()
        ctx.index.sync_async.assert_not_awaited()
    assert ctx.app.state.entity_lookups["alias"] == previous


async def test_alias_change_alone_refreshes_index_and_propagates_renames(observer):
    ctx = observer
    ctx.index.sync_async.return_value["renamed"] = [_LIGHT, _LIGHT, None]
    await _entity.resync_entity_index(ctx.app, reason="startup")
    ctx.ha.get_entity_aliases.return_value = {_LIGHT: ["Work light"]}
    ctx.index.sync_async.return_value["renamed"] = []
    task = await _start_observer(ctx)
    await task
    assert ctx.index.sync_async.await_count == 2
    ctx.cache.invalidate_by_entity_id.assert_awaited_once_with([_LIGHT], reason=_entity.NAME_CHANGE_REASON, detail=ANY)
    assert not ctx.app.state.pending_entity_name_invalidations
    assert ctx.app.state.entity_lookups["alias"] == {_LIGHT: ["Work light"]}


@pytest.mark.parametrize("source", ["aliases", "registry"])
async def test_registry_reads_propagate_cancellation(snapshot, source):
    ha = snapshot.ha
    ha.get_entity_registry.side_effect = asyncio.CancelledError
    ha.get_entity_aliases.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        if source == "aliases":
            await _entity._fetch_entity_aliases(ha, {})
        else:
            await _entity._fetch_entity_registry(ha)


@pytest.mark.parametrize("response", [ConnectionError("Offline"), "invalid json", '{"not": "a list"}'])
async def test_device_lookup_failures_match_old_device_name_and_old_area_mapping(snapshot, response):
    ctx = snapshot
    ctx.index.list_entries = Mock(return_value=[SimpleNamespace(entity_id=_LIGHT, device_name=" Desk ", area=None)])
    ctx.app.state.entity_lookups = {"area_id": {"switch.hall": "office", "switch.fan": "garage"}}
    ctx.ha.render_template = AsyncMock(side_effect=[response])
    ids, detail = await _entity._resolve_registry_event(
        ctx.app,
        ctx.ha,
        ctx.index,
        {"data": {"device_id": "device", "changes": {"name": "desk", "area_id": "office"}}},
        kind="device",
    )
    assert ids == [_LIGHT, "switch.hall"]
    assert "broad match" in detail


async def test_bulk_registry_event_keeps_refreshing_after_invalidation_and_single_entity_read_failures(
    snapshot, monkeypatch
):
    ctx = snapshot
    handlers = {}
    ws = Mock(on_event=lambda name, callback: handlers.update({name: callback}), run=AsyncMock())
    monkeypatch.setattr("app.ha_client.websocket.HAWebSocketClient", lambda: ws)
    monkeypatch.setattr(_entity, "_wait_for_ws_connection", AsyncMock(return_value=False))
    cache = SimpleNamespace(invalidate_by_entity_id=AsyncMock(side_effect=RuntimeError("Cache busy")))
    ctx.ha.clear_area_registry_cache = Mock()
    ctx.ha.get_state = AsyncMock(side_effect=[ConnectionError("Offline"), None])
    ctx.index.list_entries = Mock(return_value=[])
    ctx.index.remove_async = AsyncMock()
    ctx.app.state.sync_task = SimpleNamespace(done=lambda: False)
    await _entity.setup_entity_observers(ctx.app, "lifespan", ctx.ha, ctx.index, cache)
    try:
        event = {"data": {"entity_ids": [_LIGHT, _HIDDEN, _LIGHT, ""], "changes": {"name": "Previous"}}}
        await handlers["entity_registry_updated"](event)
        cache.invalidate_by_entity_id.assert_awaited_once_with([_LIGHT, _HIDDEN], reason="registry_event", detail=ANY)
        ctx.index.remove_async.assert_awaited_once_with(_HIDDEN)
    finally:
        for task in ctx.app.state._background_tasks:
            task.cancel()
        await asyncio.gather(*ctx.app.state._background_tasks, return_exceptions=True)


async def test_sync_completes_despite_failed_cache_invalidation(snapshot):
    ctx = snapshot
    ctx.index.sync_async.return_value["renamed"] = [_LIGHT]
    invalidate = AsyncMock(side_effect=RuntimeError("Cache busy"))
    ctx.app.state.cache_manager = SimpleNamespace(invalidate_by_entity_id=invalidate)
    await _entity.resync_entity_index(ctx.app, reason="periodic")
    invalidate.assert_awaited_once_with([_LIGHT], reason=_entity.NAME_CHANGE_REASON, detail="path=sync:periodic")
    assert _entity.entity_index_snapshot_loaded(ctx.index)
