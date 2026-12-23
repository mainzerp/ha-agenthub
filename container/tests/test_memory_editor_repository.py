"""Owner and stale-row checks for the memory editor."""

import aiosqlite
import pytest

from app.db.repositories.facts import FactRepository
from app.db.repositories.preferences import PreferenceRepository
from app.db.schema._migrations import _migrate_to_64, _run_migrations

pytestmark = pytest.mark.integration


async def test_upgrade_from_63_preserves_preferences_and_deleted_ids_stay_stale_on_retry():
    async with aiosqlite.connect(":memory:") as db:
        await db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        await db.execute("INSERT INTO schema_version VALUES (63)")
        await db.execute(
            "CREATE TABLE user_preferences (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, "
            "room TEXT NOT NULL, value TEXT NOT NULL, UNIQUE (owner, kind, room))"
        )
        await db.execute("INSERT INTO user_preferences VALUES (42, 'alice', 'station', 'kitchen', 'Jazz')")
        await db.commit()
        await _run_migrations(db)
        cursor = await db.execute("SELECT * FROM user_preferences")
        assert await cursor.fetchall() == [(42, "alice", "station", "kitchen", "Jazz")]
        await db.execute("DELETE FROM user_preferences")
        await _migrate_to_64(db)
        cursor = await db.execute("INSERT INTO user_preferences VALUES (NULL, 'alice', 'station', 'kitchen', 'News')")
        assert cursor.lastrowid > 42
        cursor = await db.execute("SELECT version FROM schema_version WHERE version = 64")
        assert await cursor.fetchall() == [(64,)]


async def test_preference_editor_only_changes_the_selected_owners_value(db_repository):
    repo = PreferenceRepository
    await repo.save("alice", "station", "kitchen", "News")
    await repo.save("alice", "station", "", "Default")
    await repo.save("bob", "station", "kitchen", "Sports")
    default, kitchen = await repo.list_for_edit("alice")
    assert default["room"] == "" and default["id"] > kitchen["id"]
    assert not await repo.replace_value("bob", kitchen["id"], "Wrong")
    assert not await repo.remove_by_id("bob", kitchen["id"])
    assert await repo.replace_value("alice", kitchen["id"], "Jazz")
    current, other = await repo.list_for_edit("alice")
    assert current == {"id": current["id"], "kind": "station", "room": "kitchen", "value": "Jazz"}
    assert current["id"] > default["id"] and other == default
    assert not await repo.replace_value("alice", kitchen["id"], "Stale")
    assert not await repo.remove_by_id("alice", kitchen["id"])
    assert (await repo.list_for("bob"))[0]["value"] == "Sports"
    await repo.save("alice", "station", "kitchen", "Voice update")
    assert not await repo.replace_value("alice", current["id"], "Stale")
    assert not await repo.remove_by_id("alice", current["id"])
    assert (await repo.list_for("alice"))[0]["value"] == "Voice update"


async def test_deleted_preference_id_cannot_be_reused(db_repository):
    repo = PreferenceRepository
    await repo.save("alice", "station", "", "First")
    old_id = (await repo.list_for_edit("alice"))[0]["id"]
    assert await repo.remove_by_id("alice", old_id)
    await repo.save("alice", "station", "", "Second")
    assert not await repo.replace_value("alice", old_id, "Stale")
    assert not await repo.remove_by_id("alice", old_id)
    assert (await repo.list_for("alice"))[0]["value"] == "Second"


@pytest.mark.parametrize("shared", [False, True])
async def test_fact_editor_preserves_topic_and_checks_scope_and_revision(db_repository, shared):
    repo = FactRepository
    await repo.save("alice", "Spare Keys", "Box", household=shared)
    old_id = (await repo.list_for("alice", household=shared))[0]["id"]
    assert not await repo.replace_value("alice", old_id, "Wrong", household=not shared)
    if not shared:
        assert not await repo.replace_value("bob", old_id, "Wrong", household=False)
    assert await repo.replace_value("bob" if shared else "alice", old_id, " Drawer ", household=shared)
    assert not await repo.replace_value("alice", old_id, "Stale", household=shared)
    assert not await repo.forget("alice", old_id, household=shared)
    (current,) = await repo.list_for("alice", household=shared)
    assert current["id"] > old_id
    assert current["topic"] == "Spare Keys" and current["value"] == "Drawer"
    for value in (" ", "x" * 241):
        with pytest.raises(ValueError):
            await repo.replace_value("alice", current["id"], value, household=shared)


async def test_editor_requires_a_nonblank_user_for_every_operation(db_repository):
    with pytest.raises(ValueError):
        await PreferenceRepository.list_for_edit(" ")
    with pytest.raises(ValueError):
        await PreferenceRepository.replace_value("\t", 1, "Jazz")
    with pytest.raises(ValueError):
        await PreferenceRepository.remove_by_id("", 1)
    with pytest.raises(ValueError):
        await FactRepository.replace_value(" ", 1, "Box", household=True)
