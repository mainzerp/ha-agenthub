"""Explicit long-lived facts, private per HA user or shared with the household."""

from app.db.schema import get_db_read, get_db_write

MAX_FACTS_PER_SCOPE = 32


def _scope(owner: str, household: bool) -> str:
    if not isinstance(owner, str) or not owner.strip() or not isinstance(household, bool):
        raise ValueError("An identified user and explicit scope are required")
    return "household" if household else f"user:{owner}"


def _fact_value(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 240:
        raise ValueError("Invalid fact length")
    return value


async def _replace_value(scope: str, fact_id: int, value: str, *, topic_key: str | None = None) -> bool:
    # Voice edits also supply a topic. Always preserve the original topic and check the row in the write itself.
    async with get_db_write() as db:
        cursor = await db.execute(
            "INSERT OR REPLACE INTO user_facts (scope, topic_key, topic, value) "
            "SELECT scope, topic_key, topic, ? FROM user_facts "
            "WHERE id = ? AND scope = ? AND (? IS NULL OR topic_key = ?)",
            (value, fact_id, scope, topic_key, topic_key),
        )
        return cursor.rowcount > 0


class FactRepository:
    """Use a fresh row ID on every write so stale edits cannot target newer facts."""

    @staticmethod
    async def list_for(owner: str, *, household: bool) -> list[dict]:
        scope = _scope(owner, household)
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT id, topic, value FROM user_facts WHERE scope = ? ORDER BY id DESC LIMIT ?",
                (scope, MAX_FACTS_PER_SCOPE),
            )
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def save(owner: str, topic: str, value: str, *, household: bool, fact_id: int | None = None) -> bool:
        scope = _scope(owner, household)
        topic = " ".join(topic.split())
        value = _fact_value(value)
        if not 1 <= len(topic) <= 80:
            raise ValueError("Invalid fact length")
        key = topic.casefold()
        if fact_id is not None:
            return await _replace_value(scope, fact_id, value, topic_key=key)
        async with get_db_write() as db:
            await db.execute(
                "INSERT OR REPLACE INTO user_facts (scope, topic_key, topic, value) VALUES (?, ?, ?, ?)",
                (scope, key, topic, value),
            )
            await db.execute(
                "DELETE FROM user_facts WHERE id IN ("
                "SELECT id FROM user_facts WHERE scope = ? ORDER BY id DESC LIMIT -1 OFFSET ?)",
                (scope, MAX_FACTS_PER_SCOPE),
            )
        return True

    @staticmethod
    async def replace_value(owner: str, fact_id: int, value: str, *, household: bool) -> bool:
        return await _replace_value(_scope(owner, household), fact_id, _fact_value(value))

    @staticmethod
    async def forget(owner: str, fact_id: int, *, household: bool) -> bool:
        scope = _scope(owner, household)
        async with get_db_write() as db:
            cursor = await db.execute("DELETE FROM user_facts WHERE id = ? AND scope = ?", (fact_id, scope))
            return cursor.rowcount > 0
