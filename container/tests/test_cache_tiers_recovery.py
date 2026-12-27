"""Compatibility reads, conditional updates and semantic routing fallback."""

import sqlite3
from collections import deque
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.cache import _base_cache, cache_manager
from app.cache.action_cache import ActionCache
from app.cache.cache_manager import CacheManager, make_semantic_entry_token
from app.cache.routing_cache import RoutingCache
from app.cache.sqlite_cache_store import COLLECTION_ROUTING_CACHE, SqliteCacheStore
from app.models.cache import CachedAction


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_manager, "track_cache_event_background", Mock())
    with closing(SqliteCacheStore(str(tmp_path / "cache.db"))) as store:
        yield store


@pytest.fixture
def legacy(store):
    """Provide the original storage API without atomic operations or sidecar indexes."""
    return SimpleNamespace(
        get=store.get,
        delete=store.delete,
        update_metadata=store.update_metadata,
        count=store.count,
        upsert=store.upsert,
    )


async def test_legacy_config_warns_once_and_yields_to_canonical_settings(legacy, monkeypatch, caplog):
    keys = {"cache.response.enabled": "off", "cache.response.max_entries": "42"}
    monkeypatch.setattr(_base_cache, "_LEGACY_WARNING_KEYS", deque())
    monkeypatch.setattr(_base_cache.SettingsRepository, "get_value", AsyncMock(side_effect=keys.get))
    cache = ActionCache(legacy)
    await cache.load_config()
    await cache.reload_config()
    assert caplog.text.count("Using legacy cache setting cache.response.enabled") == 1
    assert cache.get_stats()["max_entries"] == 42
    cache.store(
        query_text="desk",
        agent_id="light-agent",
        cached_action=CachedAction(service="light/turn_on", entity_id="light.desk"),
        response_text="On",
    )
    assert cache.count() == 0 and cache.lookup("desk") == (None, None)
    keys.update({"cache.action.enabled": "not-a-boolean", "cache.action.max_entries": "invalid"})
    await cache.reload_config()
    assert cache.get_stats()["enabled"] is True
    assert cache.get_stats()["max_entries"] == 50000


def test_legacy_compare_and_swap_retains_hits_and_rejects_stale_maintenance(legacy):
    cache = RoutingCache(legacy)
    cache.store(query_text="desk", agent_id="light-agent")
    key, hit, _ = cache.lookup_with_id("desk")
    stamp = hit.created_at
    assert cache.patch_if_unchanged(key, expected_created_at=stamp, patch={"confidence": "0.91"})
    assert not cache.patch_if_unchanged(key, expected_created_at="old", patch={"confidence": "0.01"})
    assert not cache.invalidate_if_unchanged(key, expected_created_at="old")
    updated, _ = cache.lookup("desk")
    assert updated.confidence == 0.91 and updated.hit_count == 2
    assert cache.invalidate_if_unchanged(key, expected_created_at=stamp)
    assert not cache.patch_if_unchanged(key, expected_created_at=stamp, patch={"confidence": "0.5"})
    cache.flush_pending()
    assert cache.count() == 0


def test_legacy_scans_remove_only_matching_entities_and_damaged_schema(legacy):
    cache = RoutingCache(legacy)
    raw_ids = [["LIGHT.Desk"], "light.desk,switch.hall", "   ", "{}", ["switch.hall"]]
    legacy.upsert(
        COLLECTION_ROUTING_CACHE,
        ids=["list", "csv", "blank", "object", "malformed"],
        metadatas=[{"entity_ids": ids, "schema_version": "bad" if ids == ["switch.hall"] else "6"} for ids in raw_ids],
    )
    assert cache.invalidate_by_entity_id([]) == 0
    assert cache.invalidate_by_entity_id(["light.desk"]) == 2
    assert cache.purge_legacy_schema_entries(6) == 1
    assert set(legacy.get(COLLECTION_ROUTING_CACHE)["ids"]) == {"blank", "object"}


@pytest.mark.parametrize("shape", ["nested", "scalar"])
def test_legacy_action_read_shapes_accept_valid_dicts_and_ignore_malformed_entries(legacy, shape):
    cache = ActionCache(legacy)
    key = cache.make_entry_id("desk")
    meta = {"cached_action": {"service": "light/turn_on", "entity_id": "light.desk"}}

    def lookup(*args, **kwargs):
        return {
            "ids": [key],
            "documents": [["desk"]] if shape == "nested" else "desk",
            "metadatas": [[meta]] if shape == "nested" else meta,
        }

    legacy.get = lookup
    hit, score = cache.lookup("desk")
    assert hit.query_text == "desk" and hit.cached_action.entity_id == "light.desk" and score == 1
    for invalid in ({"service": "light/turn_on"}, True):
        meta["cached_action"] = invalid
        assert cache.lookup_with_id("desk") == (key, None, None)


async def test_legacy_store_has_no_semantic_backfill_or_search(legacy, monkeypatch):
    monkeypatch.setattr(_base_cache.SettingsRepository, "get_value", AsyncMock(return_value="true"))
    cache = RoutingCache(legacy)
    await cache.load_config()
    cache.store(query_text="lamp", agent_id="light-agent")
    key = cache.make_entry_id("lamp")
    assert not cache.semantic_available()
    assert cache.lookup_semantic([1.0, 0.0]) == (None, None, None)
    assert cache.has_embedding(key)
    assert not cache.store_embedding(key, [1.0, 0.0])
    assert not cache.store_embedding(key, [])
    assert cache.lookup("lamp")[0].agent_id == "light-agent"


async def test_embedding_outage_keeps_exact_routes_and_retries_only_once_per_inflight_hit(store, monkeypatch):
    manager = CacheManager(store)
    manager._routing_cache._semantic_enabled = True
    engine = SimpleNamespace(
        model_id="test", embed=AsyncMock(side_effect=[RuntimeError("Offline"), RuntimeError("Busy"), [1.0, 0.0]])
    )
    monkeypatch.setattr(cache_manager, "get_embedding_engine", AsyncMock(return_value=engine))
    scheduled = []
    monkeypatch.setattr(cache_manager, "spawn", lambda coro, **kwargs: scheduled.append(coro))
    await manager.store_routing_only_async("desk", "light-agent", 1.0)
    key = manager._routing_cache.make_entry_id("desk")
    assert not store.has_routing_embedding(key)
    for _ in range(2):
        assert (await manager.try_routing_skip(query_text="desk")).agent_id == "light-agent"
    assert len(scheduled) == 1
    await scheduled.pop()
    assert not store.has_routing_embedding(key)
    await manager.try_routing_skip(query_text="desk")
    await scheduled.pop()
    assert store.has_routing_embedding(key)
    assert engine.embed.await_count == 3


async def test_semantic_storage_errors_keep_exact_route_available(store, monkeypatch):
    manager = CacheManager(store)
    manager.store_routing_only("desk", "light-agent", 1.0)
    routing = manager._routing_cache
    routing._semantic_enabled = True
    unavailable = Mock(side_effect=sqlite3.OperationalError("Unavailable"))
    monkeypatch.setattr(store, "count", unavailable)
    assert await manager.try_routing_skip(query_text="unrelated") is None
    monkeypatch.setattr(store, "search_routing_embeddings", unavailable)
    assert routing.lookup_semantic([1.0, 0.0]) == (None, None, None)
    key = routing.make_entry_id("desk")
    monkeypatch.setattr(store, "has_routing_embedding", unavailable)
    assert routing.has_embedding(key)
    monkeypatch.setattr(store, "search_routing_embeddings", Mock(return_value=[("missing", 0.0), (key, 0.0)]))
    monkeypatch.setattr(store, "drop_routing_embeddings", unavailable)
    assert routing.lookup_semantic([1.0, 0.0], embedding_model="other") == (None, None, None)
    unavailable.assert_called_with([key])
    assert routing.lookup("desk")[0].agent_id == "light-agent"


def test_suppression_eviction_only_removes_oldest_query_and_preserves_neighbour(store, monkeypatch):
    monkeypatch.setattr(cache_manager, "_MAX_SEMANTIC_SUPPRESSIONS", 2)
    manager = CacheManager(store)
    manager.store_routing_only("desk", "light-agent", 1.0)
    neighbour = manager._routing_cache.make_entry_id("desk")
    for query in ("one", "two", "one", "three"):
        manager.invalidate_routing(make_semantic_entry_token(query, neighbour))
    assert not manager._suppressed_neighbours("two")
    assert manager._suppressed_neighbours("one") == {neighbour}
    assert manager._suppressed_neighbours("three") == {neighbour}
    assert store.count(COLLECTION_ROUTING_CACHE) == 1
