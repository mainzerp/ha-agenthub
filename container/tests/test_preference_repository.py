"""Personal preference persistence and schema upgrades."""

import aiosqlite
import pytest

from app.db.repositories.preferences import PreferenceRepository
from app.db.schema._migrations import _migrate_to_62, _run_migrations

pytestmark = pytest.mark.integration


async def test_upgrade_from_61_preserves_saved_preferences_on_retry():
    async with aiosqlite.connect(":memory:") as db:
        await db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        await db.execute("INSERT INTO schema_version VALUES (61)")
        await _run_migrations(db)
        await db.execute(
            "INSERT INTO user_preferences (owner, kind, room, value) VALUES ('alice', 'station', '', 'Radio')"
        )
        await _migrate_to_62(db)
        cursor = await db.execute("SELECT version FROM schema_version WHERE version = 62")
        assert await cursor.fetchall() == [(62,)]
        cursor = await db.execute("SELECT value FROM user_preferences")
        assert await cursor.fetchall() == [("Radio",)]


async def test_defaults_are_scoped_by_owner_kind_and_room(db_repository):
    repo = PreferenceRepository
    assert await repo.list_for("alice") == []
    await repo.save("alice", "station", "", "Default")
    await repo.save("alice", "station", "kitchen", "Old station")
    await repo.save("alice", "playlist", "kitchen", "Breakfast")
    await repo.save("bob", "station", "kitchen", "Sports")
    await repo.save("alice", "station", "kitchen", "Rock 'n' roll")
    assert await repo.list_for("alice") == [
        {"kind": "station", "room": "kitchen", "value": "Rock 'n' roll"},
        {"kind": "playlist", "room": "kitchen", "value": "Breakfast"},
        {"kind": "station", "room": "", "value": "Default"},
    ]
    assert await repo.forget("alice", "station", "kitchen")
    assert not await repo.forget("alice", "station", "kitchen")
    assert await repo.list_for("bob") == [{"kind": "station", "room": "kitchen", "value": "Sports"}]
    assert [row["value"] for row in await repo.list_for("alice")] == ["Breakfast", "Default"]


async def test_eviction_counts_only_the_owner_and_keeps_recent_updates(db_repository):
    repo = PreferenceRepository
    await repo.save("bob", "station", "", "Sports")
    for i in range(32):
        await repo.save("alice", "station", f"room{i}", str(i))
    await repo.save("alice", "station", "room0", "Updated")
    await repo.save("alice", "station", "room32", "New")
    assert await repo.forget("alice", "station", "room1") is False
    rows = await repo.list_for("alice")
    assert len(rows) == 32
    assert [row["value"] for row in rows[:2]] == ["New", "Updated"]
    assert await repo.list_for("bob") == [{"kind": "station", "room": "", "value": "Sports"}]


async def test_empty_owner_cannot_create_a_shared_bucket(db_repository):
    with pytest.raises(aiosqlite.IntegrityError):
        await PreferenceRepository.save("", "station", "", "Radio")
    assert await PreferenceRepository.list_for("") == []
