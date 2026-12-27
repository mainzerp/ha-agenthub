"""Persistence, rollback and extension failure handling for the SQLite cache."""

import sqlite3
from contextlib import closing

import pytest

from app.cache.routing_cache import RoutingCache
from app.cache.sqlite_cache_store import (
    COLLECTION_ACTION_CACHE as ACTION,
)
from app.cache.sqlite_cache_store import (
    COLLECTION_ROUTING_CACHE as ROUTING,
)
from app.cache.sqlite_cache_store import SqliteCacheStore


@pytest.fixture
def store(tmp_path):
    with closing(SqliteCacheStore(str(tmp_path / "cache.db"))) as store:
        yield store


def test_empty_id_filter_never_reads_every_row(store):
    store.upsert(ROUTING, ["one", "two"])
    assert store.get(ROUTING, ids=[]) == {"ids": [], "documents": [], "metadatas": []}
    assert store.get(ROUTING, ids=[], include=[]) == {"ids": []}


def test_offset_without_limit_returns_remaining_rows(store):
    store.upsert(ACTION, ["one", "two", "three"])
    assert store.get(ACTION, offset=1)["ids"] == store.get(ACTION)["ids"][1:]
    assert store.get(ACTION, offset=3)["ids"] == []


def test_first_semantic_miss_does_not_block_hit_count_flush(store):
    store.upsert(ROUTING, ["route"])
    assert store.search_routing_embeddings([1.0, 0.0], 3) == []
    store.update_access_stats(ROUTING, ["route"], [{"hit_count": "1"}])
    assert store.get(ROUTING)["metadatas"] == [{"hit_count": "1"}]


def test_dimension_change_during_lookup_allows_immediate_metadata_write(store):
    store.upsert(ROUTING, ["route"], embeddings=[[1.0, 0.0]])
    assert store.search_routing_embeddings([1.0, 0.0], 1) == [("route", pytest.approx(0.0))]
    assert store.search_routing_embeddings([1.0, 0.0, 0.0], 1) == []
    store.update_metadata(ROUTING, ["route"], [{"language": "en"}])
    assert store.get(ROUTING)["metadatas"] == [{"language": "en"}]
    assert not store.has_routing_embedding("route")


def test_unavailable_vector_extension_preserves_exact_routing(tmp_path, monkeypatch):
    def unavailable(conn):
        raise sqlite3.OperationalError("Missing extension")

    monkeypatch.setattr("sqlite_vec.load", unavailable)
    with closing(SqliteCacheStore(str(tmp_path / "cache.db"))) as db:
        assert not db.vec_available
        routing = RoutingCache(db)
        routing.store(query_text="desk light", agent_id="light-agent", embedding=[0.0, 1.0])
        entry_id = routing.make_entry_id("desk light")
        assert routing.has_embedding(entry_id)  # Suppress futile semantic backfill.
        assert not routing.store_embedding(entry_id, [1.0, 0.0])
        assert db.search_routing_embeddings([1.0, 0.0], 5) == []
        db.drop_routing_embeddings([entry_id])
        hit, score = routing.lookup("Desk light!")
        assert hit.agent_id == "light-agent" and score == 1
        routing.invalidate_by_entry_id(entry_id)
        assert db.count(ROUTING) == 0


@pytest.mark.parametrize("operation", ["upsert", "update_metadata", "update_access_stats"])
def test_batch_failure_rolls_back_first_write_and_allows_retry(store, operation):
    ids = ["one", "two"]
    original = {"entity_ids": ["light.office"], "hit_count": "3"}
    store.upsert(ACTION, ids, metadatas=[original, original])
    replacement = {"entity_ids": ["light.desk"], "hit_count": "4"}
    write = getattr(store, operation)
    with pytest.raises(TypeError, match="serializable"):
        write(ACTION, ids, metadatas=[replacement, {"hit_count": object()}])
    assert store.get(ACTION)["metadatas"] == [original, original]
    assert store.find_entries_by_entity_ids(ACTION, ["light.desk"]) == []
    write(ACTION, ids, metadatas=[replacement, replacement])
    assert all(row["hit_count"] == "4" for row in store.get(ACTION)["metadatas"])


@pytest.mark.parametrize("operation", ["patch", "delete"])
def test_failed_conditional_invalidation_does_not_detach_sidecar(store, operation):
    original = {"entity_ids": ["light.old"], "created_at": "before"}
    store.upsert(ACTION, ["key"], metadatas=[original])
    store._conn.execute(
        "CREATE TRIGGER blocked BEFORE DELETE ON action_cache_entities BEGIN SELECT RAISE(ABORT, 'busy'); END"
    )
    expected = {"created_at": "before"}
    with pytest.raises(sqlite3.IntegrityError, match="busy"):
        if operation == "patch":
            store.patch_metadata_if_matches(ACTION, "key", expected, {"entity_ids": '["light.new"]'})
        else:
            store.delete_if_metadata_matches(ACTION, "key", expected)
    assert store.get(ACTION)["metadatas"] == [original]
    assert store.find_entries_by_entity_ids(ACTION, ["light.old"]) == ["key"]
    store._conn.execute("DROP TRIGGER blocked")
    assert store.delete_if_metadata_matches(ACTION, "key", expected)
    assert store.find_entries_by_entity_ids(ACTION, ["light.old"]) == []


def test_reopen_repairs_sidecars_for_damaged_legacy_metadata(store):
    store.upsert(ACTION, ["corrupt", "legacy"], metadatas=[{}, {"schema_version": "?", "entity_ids": "123"}])
    with store._conn:
        store._conn.execute("UPDATE action_cache SET metadata_json = '{' WHERE entry_id = 'corrupt'")
        store._conn.execute("PRAGMA user_version = 0")
    store.close()
    assert set(store.find_entries_below_schema_version(ACTION, 6)) == {"corrupt", "legacy"}
    assert store.find_entries_by_entity_ids(ACTION, ["123"]) == []
    assert store.get(ACTION, ids=["corrupt"])["metadatas"] == [{}]
    assert not store.patch_metadata_if_matches(ACTION, "corrupt", {}, {"response_text": "unsafe"})
    assert not store.delete_if_metadata_matches(ACTION, "corrupt", {})
    store.update_access_stats(ACTION, ["missing", "corrupt"], [{"hit_count": "1"}, {"hit_count": "2"}])
    assert store.get(ACTION, ids=["corrupt"])["metadatas"] == [{"hit_count": "2"}]
    assert store.count(ACTION) == 2


def test_failed_semantic_backfill_and_delete_leave_previous_vector_searchable(store):
    store.upsert(ROUTING, ["route"], metadatas=[{"language": "en"}], embeddings=[[1.0, 0.0]])
    assert not store.store_routing_embedding("missing", [1.0, 0.0])
    assert not store.store_routing_embedding("route", [])
    for action in ("INSERT", "DELETE"):
        store._conn.execute(
            f"CREATE TRIGGER blocked BEFORE {action} ON routing_cache_embeddings BEGIN SELECT RAISE(ABORT, 'busy'); END"
        )
        if action == "INSERT":
            assert not RoutingCache(store).store_embedding("route", [0.0, 1.0], model_id="new")
        else:
            with pytest.raises(sqlite3.IntegrityError, match="busy"):
                store.drop_routing_embeddings(["route"])
        store._conn.execute("DROP TRIGGER blocked")
        assert store.search_routing_embeddings([1.0, 0.0], 1) == [("route", pytest.approx(0.0))]
        assert store.get(ROUTING)["metadatas"] == [{"language": "en"}]
    assert store.delete_if_metadata_matches(ROUTING, "route", {"language": "en"})
    assert not store.has_routing_embedding("route")


def test_lazy_embedding_replaces_broken_metadata_and_tags_the_model(store):
    store.upsert(ROUTING, ["key"])
    with store._conn:
        store._conn.execute("UPDATE routing_cache SET metadata_json = '{'")
    assert store.store_routing_embedding("key", [0.0, 1.0], model_id="new")
    assert store.get(ROUTING)["metadatas"] == [{"embedding_model": "new"}]
    assert store.search_routing_embeddings([0.0, 1.0], 1) == [("key", pytest.approx(0.0))]
