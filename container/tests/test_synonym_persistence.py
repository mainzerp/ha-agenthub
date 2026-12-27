"""Query synonym cache keys, persisted payloads and eviction policy."""

from types import SimpleNamespace

import pytest

from app.db.repositories import query_synonym_cache
from app.db.repositories.query_synonym_cache import QuerySynonymCacheRepository as Synonyms
from app.db.schema import get_db_write

pytestmark = pytest.mark.usefixtures("db_repository")


async def test_normalized_keys_preserve_language_and_distinguish_empty_hits_from_misses():
    await Synonyms.put("  Lamp  ", " EN ", ["  light ", "", "  ", *[f"alias{i}" for i in range(10)]])
    expected = ["light", *[f"alias{i}" for i in range(7)]]
    assert await Synonyms.get("LAMP", "en") == expected
    assert await Synonyms.get("lamp", "") is None
    await Synonyms.put("lamp", "", [])
    assert await Synonyms.get("lamp", "") == []
    assert await Synonyms.get("lamp", "en") == expected

    await Synonyms.put(" ", "en", ["unused"])
    await Synonyms.touch("", "en")
    await Synonyms.touch("missing", "en")
    assert await Synonyms.get(" ", "en") is None
    assert await Synonyms.count() == 2
    assert await Synonyms.clear_all() == 2
    assert await Synonyms.count() == 0


async def test_refresh_preserves_creation_time_and_popularity(monkeypatch):
    now = 100
    monkeypatch.setattr(query_synonym_cache, "time", SimpleNamespace(time=lambda: now))
    await Synonyms.put("lamp", "en", ["old"])
    now = 120
    await Synonyms.touch("  LAMP ", "EN")
    now = 140
    await Synonyms.put("Lamp", "en", ["light"])
    now = 160
    await Synonyms.put("lamp", "", ["bulb"])
    assert await Synonyms.list_top(limit=1) == [
        {
            "token": "lamp",
            "language": "en",
            "expansions": ["light"],
            "created_at": 100,
            "last_used_at": 140,
            "hit_count": 1,
        }
    ]
    assert await Synonyms.count() == 2


async def test_touch_controls_lru_order_and_expiry_boundary(monkeypatch):
    now = 100
    monkeypatch.setattr(query_synonym_cache, "time", SimpleNamespace(time=lambda: now))
    await Synonyms.put("lamp", "en", ["light"])
    now = 110
    await Synonyms.put("fan", "en", ["vent"])
    now = 120
    await Synonyms.put("heater", "en", ["radiator"])
    now = 130
    await Synonyms.touch("lamp", "en")
    assert [row["token"] for row in await Synonyms.list_top()] == ["lamp", "heater", "fan"]
    assert await Synonyms.evict_lru(max_rows=3) == 0
    assert await Synonyms.evict_lru(max_rows=2) == 1
    assert await Synonyms.get("fan", "en") is None

    now = 140
    assert await Synonyms.purge_expired(ttl_seconds=0) == 0
    assert await Synonyms.purge_expired(ttl_seconds=10) == 1
    assert await Synonyms.get("heater", "en") is None
    assert await Synonyms.get("lamp", "en") == ["light"]


async def test_invalid_cached_payloads_do_not_break_lookup_or_admin_listing(caplog):
    async with get_db_write() as db:
        await db.executemany(
            "INSERT INTO query_synonym_cache (token, expansions, created_at, last_used_at) VALUES (?, ?, 1, 1)",
            [("broken", "{"), ("object", "{}"), ("mixed", '["lamp", null, 3, "", "light"]')],
        )
    assert await Synonyms.get("broken", "") == []
    assert "Malformed JSON" in caplog.text
    assert await Synonyms.get("object", "") == []
    assert await Synonyms.get("mixed", "") == ["lamp", "light"]
    rows = {row["token"]: row["expansions"] for row in await Synonyms.list_top()}
    assert rows["broken"] == []
