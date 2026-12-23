"""Explicit preferences owned by a single Home Assistant user."""

from app.db.schema import get_db_read, get_db_write

MAX_PREFERENCES_PER_USER = 32


class PreferenceRepository:
    """Store one default per kind and room, with the empty room denoting a user-wide default."""

    @staticmethod
    async def list_for(owner: str) -> list[dict[str, str]]:
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT kind, room, value FROM user_preferences WHERE owner = ? ORDER BY id DESC LIMIT ?",
                (owner, MAX_PREFERENCES_PER_USER),
            )
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def save(owner: str, kind: str, room: str, value: str) -> None:
        async with get_db_write() as db:
            # Replacing gives updates a fresh id, so eviction is deterministic even for simultaneous saves.
            await db.execute(
                "INSERT OR REPLACE INTO user_preferences (owner, kind, room, value) VALUES (?, ?, ?, ?)",
                (owner, kind, room, value),
            )
            await db.execute(
                "DELETE FROM user_preferences WHERE id IN ("
                "SELECT id FROM user_preferences WHERE owner = ? ORDER BY id DESC LIMIT -1 OFFSET ?)",
                (owner, MAX_PREFERENCES_PER_USER),
            )

    @staticmethod
    async def forget(owner: str, kind: str, room: str) -> bool:
        async with get_db_write() as db:
            cursor = await db.execute(
                "DELETE FROM user_preferences WHERE owner = ? AND kind = ? AND room = ?",
                (owner, kind, room),
            )
            return cursor.rowcount > 0
