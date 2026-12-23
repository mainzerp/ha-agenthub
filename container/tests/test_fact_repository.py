"""Persistence, stale edits and ownership boundaries for explicit facts."""

import aiosqlite
import pytest

from app.db.repositories.facts import FactRepository
from app.db.schema._migrations import _migrate_to_62, _migrate_to_63, _run_migrations

pytestmark = pytest.mark.integration


async def test_upgrade_from_62_preserves_preferences_and_retries_safely():
    async with aiosqlite.connect(":memory:") as db:
        await db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        await _migrate_to_62(db)
        await db.execute("INSERT INTO user_preferences (owner, kind, room, value) VALUES ('alice', 'station', '', 'A')")
        await _run_migrations(db)
        await db.execute(
            "INSERT INTO user_facts (scope, topic_key, topic, value) VALUES ('household', 'keys', 'Keys', 'Drawer')"
        )
        await _migrate_to_63(db)
        cursor = await db.execute("SELECT version FROM schema_version WHERE version = 63")
        assert await cursor.fetchall() == [(63,)]
        cursor = await db.execute("SELECT value FROM user_preferences")
        assert await cursor.fetchall() == [("A",)]
        cursor = await db.execute("SELECT value FROM user_facts")
        assert await cursor.fetchall() == [("Drawer",)]


async def test_private_and_shared_scopes_cannot_collide(db_repository):
    repo = FactRepository
    assert await repo.save("household", "Keys", "Personal", household=False)
    assert await repo.save("alice", "Keys", "Shared", household=True)
    personal = await repo.list_for("household", household=False)
    shared = await repo.list_for("bob", household=True)
    assert personal == [{"id": personal[0]["id"], "topic": "Keys", "value": "Personal"}]
    assert shared == [{"id": shared[0]["id"], "topic": "Keys", "value": "Shared"}]
    assert await repo.list_for("bob", household=False) == []
    private_id = personal[0]["id"]
    assert not await repo.save("bob", "Keys", "Wrong", household=False, fact_id=private_id)
    assert not await repo.save("household", "Keys", "Wrong", household=True, fact_id=private_id)
    assert not await repo.forget("bob", private_id, household=False)
    assert not await repo.forget("household", private_id, household=True)
    assert not await repo.forget("alice", shared[0]["id"], household=False)
    assert await repo.save("bob", "Keys", "New", household=True, fact_id=shared[0]["id"])
    current = await repo.list_for("alice", household=True)
    assert current[0]["value"] == "New"
    assert await repo.forget("alice", current[0]["id"], household=True)
    assert await repo.list_for("bob", household=True) == []
    assert await repo.list_for("household", household=False) == personal


@pytest.mark.parametrize("shared", [False, True])
async def test_duplicate_topics_replace_and_stale_ids_never_apply(db_repository, shared):
    repo = FactRepository
    assert await repo.save("alice", "  Spare   Keys ", "First", household=shared)
    first = (await repo.list_for("alice", household=shared))[0]
    assert first["topic"] == "Spare Keys"
    assert await repo.save("alice", "SPARE keys", "Second", household=shared)
    rows = await repo.list_for("alice", household=shared)
    assert len(rows) == 1 and rows[0]["id"] > first["id"]
    assert not await repo.save("alice", "Spare keys", "Stale", household=shared, fact_id=first["id"])
    assert not await repo.save("alice", "Changed topic", "Wrong", household=shared, fact_id=rows[0]["id"])
    assert await repo.save("alice", "Spare keys", "Alice's drawer", household=shared, fact_id=rows[0]["id"])
    current = (await repo.list_for("alice", household=shared))[0]
    assert current["id"] > rows[0]["id"] and current["value"] == "Alice's drawer"
    assert not await repo.forget("alice", rows[0]["id"], household=shared)
    assert await repo.forget("alice", current["id"], household=shared)
    assert await repo.save("alice", "Other", "Fourth", household=shared)
    assert not await repo.forget("alice", current["id"], household=shared)


@pytest.mark.parametrize("shared", [False, True])
async def test_eviction_applies_to_one_scope_and_keeps_recent_edits(db_repository, shared):
    repo = FactRepository
    await repo.save("bob", "Personal", "Mine", household=False)
    await repo.save("alice", "Other scope", "Keep", household=not shared)
    for i in range(32):
        await repo.save("bob" if shared else "alice", f"Item {i}", str(i), household=shared)
    await repo.save("alice", "Item 0", "Updated", household=shared)
    await repo.save("alice", "Item 32", "New", household=shared)
    rows = await repo.list_for("alice", household=shared)
    assert len(rows) == 32
    assert [row["value"] for row in rows[:2]] == ["New", "Updated"]
    assert "Item 1" not in {row["topic"] for row in rows}
    assert (await repo.list_for("bob", household=False))[0]["value"] == "Mine"
    assert (await repo.list_for("alice", household=not shared))[0]["value"] == "Keep"


@pytest.mark.parametrize("shared", [False, True])
async def test_blank_owner_denied_even_for_shared_facts(db_repository, shared):
    with pytest.raises(ValueError):
        await FactRepository.save(" ", "Keys", "Drawer", household=shared)
    with pytest.raises(ValueError):
        await FactRepository.list_for("", household=shared)
    with pytest.raises(ValueError):
        await FactRepository.forget("\t", 1, household=shared)


@pytest.mark.parametrize("topic,value", [("", "box"), ("keys", "  "), ("x" * 81, "ok"), ("ok", "x" * 241)])
async def test_lengths_are_checked(db_repository, topic, value):
    with pytest.raises(ValueError):
        await FactRepository.save("alice", topic, value, household=True)
