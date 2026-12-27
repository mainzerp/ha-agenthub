"""Entity index persistence with real sqlite-vec and a small offline embedding model."""

import asyncio
import sqlite3
from unittest.mock import AsyncMock

import pytest

from app.cache import vector_store
from app.cache.vector_store import COLLECTION_ENTITY_INDEX as INDEX
from app.cache.vector_store import COLLECTION_RESPONSE_CACHE as LEGACY


class _Embeddings:
    def get_info(self):
        return {"dimensions": 2}

    async def embed_batch(self, texts):
        vectors = {"kitchen": [1.0, 0.0], "hall": [0.0, 1.0], "garage": [-1.0, 0.0]}
        return [vectors[text] for text in texts]


@pytest.fixture
async def store(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_store, "_store", None)
    monkeypatch.setattr(vector_store.settings, "chromadb_persist_dir", str(tmp_path))
    monkeypatch.setattr(vector_store, "get_embedding_engine", AsyncMock(return_value=_Embeddings()))
    try:
        yield await vector_store.get_vector_store()
    finally:
        await asyncio.to_thread(vector_store.close_vector_store)


async def test_restart_preserves_entities_and_discards_legacy_responses(store):
    assert await vector_store.get_vector_store() is store
    await store.aadd(INDEX, ids=["light.kitchen"], documents=["kitchen"], metadatas=[{"domain": "light"}])
    await store.aadd(LEGACY, ids=["response"], embeddings=[[1.0, 0.0]])
    assert await store.acount(LEGACY) == 1
    await asyncio.to_thread(store.close)

    reopened = await vector_store.get_vector_store()
    assert reopened is not store
    assert await reopened.acount(LEGACY) == 0
    assert await reopened.aquery(INDEX, query_texts=["kitchen"]) == {
        "ids": [["light.kitchen"]],
        "documents": [["kitchen"]],
        "metadatas": [[{"domain": "light"}]],
        "distances": [[pytest.approx(0.0)]],
    }


async def test_upsert_replaces_vector_document_and_metadata_together(store):
    await store.aadd(INDEX, ids=["light.main", "switch.hall"], documents=["kitchen", "hall"])
    await store.aupsert(INDEX, ids=["light.main"], documents=["garage"], metadatas=[{"room": "garage"}])
    assert await store.acount(INDEX) == 2
    result = await store.aquery(INDEX, query_texts=["garage", "kitchen"], n_results=1)
    assert result["ids"] == [["light.main"], ["switch.hall"]]
    assert result["documents"] == [["garage"], ["hall"]]
    assert result["metadatas"] == [[{"room": "garage"}], [{}]]
    assert result["distances"] == [[pytest.approx(0.0)], [pytest.approx(1.0)]]

    await store.adelete(INDEX, ids=["light.main", "missing"])
    assert await store.acount(INDEX) == 1
    assert await store.aquery(INDEX, query_texts=["garage"], include=[]) == {"ids": [["switch.hall"]]}


async def test_get_pages_by_entity_id_and_distinguishes_empty_selection_from_full_scan(store):
    await store.aadd(
        INDEX, ids=["light.kitchen", "light.garage", "light.hall"], documents=["kitchen", "garage", "hall"]
    )
    assert await store.aget(INDEX, ids=[]) == {"ids": [], "documents": [], "metadatas": []}
    assert await store.aget(INDEX, ids=[], include=[]) == {"ids": []}
    assert await store.aget(INDEX, offset=1, limit=1, include=["documents"]) == {
        "ids": ["light.hall"],
        "documents": ["hall"],
    }
    assert await store.aget(INDEX, ids=["missing", "light.kitchen"], include=[]) == {"ids": ["light.kitchen"]}


async def test_metadata_filters_keep_search_results_aligned(store):
    await store.aadd(
        INDEX,
        ids=["light.kitchen", "light.hall", "switch.garage"],
        documents=["kitchen", "hall", "garage"],
        metadatas=[
            {"domain": "light", "floor": 1},
            {"domain": "light", "floor": 2},
            {"domain": "switch", "floor": 2},
        ],
    )
    where = {"domain": {"$in": ["light", "fan"]}, "floor": {"$eq": 2}}
    assert await store.aget(INDEX, where=where) == {
        "ids": ["light.hall"],
        "documents": ["hall"],
        "metadatas": [{"domain": "light", "floor": 2}],
    }
    result = await store.aquery(INDEX, query_texts=["kitchen"], where=where)
    assert result["ids"] == [["light.hall"]]
    assert result["distances"] == [[pytest.approx(1.0)]]
    assert result["documents"] == [["hall"]]
    assert result["metadatas"] == [[{"domain": "light", "floor": 2}]]


def test_reopening_collection_by_name_recovers_persisted_documents(store):
    store.add(INDEX, ids=["light.hall"], documents=["hall"])
    store.close()
    store.close()
    handle = store.get_collection(INDEX)
    assert handle.get(INDEX, include=["documents"]) == {"ids": ["light.hall"], "documents": ["hall"]}


async def test_wrong_dimension_on_insert_and_query_leaves_other_entities_searchable(store):
    await store.aadd(INDEX, ids=["switch.hall"], documents=["hall"])
    with pytest.raises(sqlite3.OperationalError, match=r"(?i)dimension"):
        await store.aupsert(INDEX, ids=["light.kitchen"], embeddings=[[1.0, 0.0, 0.0]])
    with pytest.raises(sqlite3.OperationalError, match=r"(?i)dimension"):
        await store.aquery(INDEX, query_embeddings=[[1.0, 0.0, 0.0]])
    assert await store.aget(INDEX, include=[]) == {"ids": ["switch.hall"]}
    assert await store.aquery(INDEX, query_texts=["hall"], include=[]) == {"ids": [["switch.hall"]]}


async def test_failed_batch_replacement_preserves_search_and_original_documents(store):
    await store.aadd(INDEX, ids=["light.main"], documents=["kitchen"], metadatas=[{"room": "kitchen"}])
    with pytest.raises(sqlite3.OperationalError, match=r"(?i)dimension"):
        await store.aupsert(
            INDEX,
            ids=["switch.hall", "light.main"],
            documents=["hall", "garage"],
            embeddings=[[0.0, 1.0], [1.0, 0.0, 0.0]],
        )
    result = await store.aquery(INDEX, query_texts=["kitchen"])
    assert result["ids"] == [["light.main"]]
    assert result["documents"] == [["kitchen"]]
    assert result["metadatas"] == [[{"room": "kitchen"}]]
    assert await store.acount(INDEX) == 1


async def test_offset_without_limit_returns_all_remaining_ids_in_order(store):
    await store.aadd(INDEX, ids=["light.main", "light.hall", "light.garage"], documents=["kitchen", "hall", "garage"])
    assert await store.aget(INDEX, offset=1, include=[]) == {"ids": ["light.hall", "light.main"]}
    assert await store.aget(INDEX, offset=3, include=[]) == {"ids": []}


def test_read_only_store_rejects_mutations_without_losing_metadata_or_vectors(store):
    store.add(INDEX, ids=["light.hall"], documents=["hall"], metadatas=[{"state": "on"}])
    store._conn.execute("PRAGMA query_only = ON")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.update_metadata(INDEX, ["light.hall"], [{"state": "off"}])
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.delete(INDEX, ["light.hall"])
    result = store.query(INDEX, query_texts=["hall"])
    assert result["ids"] == [["light.hall"]]
    assert result["metadatas"] == [[{"state": "on"}]]
