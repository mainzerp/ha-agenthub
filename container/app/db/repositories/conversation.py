"""Conversation history CRUD."""

from __future__ import annotations

from types import EllipsisType
from typing import Any

from app.db.schema import get_db_read, get_db_write

# The internal history scope must stay out of public and admin responses.
_SELECT_CONVERSATIONS = (
    "SELECT id, conversation_id, user_text, agent_id, response_text, action_executed, "
    "cache_hit, latency_ms, user_id, device_id, created_at FROM conversations"
)


class ConversationRepository:
    """CRUD for conversation history."""

    @staticmethod
    async def insert(
        conversation_id: str,
        user_text: str,
        agent_id: str | None = None,
        response_text: str | None = None,
        action_executed: str | None = None,
        cache_hit: str | None = None,
        latency_ms: float | None = None,
        user_id: str | None = None,
        device_id: str | None = None,
        history_scope: str | None = None,
    ) -> int:
        async with get_db_write() as db:
            cursor = await db.execute(
                "INSERT INTO conversations "
                "(conversation_id, user_text, agent_id, response_text, "
                "action_executed, cache_hit, latency_ms, user_id, device_id, history_scope) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    conversation_id,
                    user_text,
                    agent_id,
                    response_text,
                    action_executed,
                    cache_hit,
                    latency_ms,
                    user_id,
                    device_id,
                    history_scope,
                ),
            )
            return cursor.lastrowid or 0

    @staticmethod
    async def list_recent(limit: int = 50) -> list[dict[str, Any]]:
        async with get_db_read() as db:
            cursor = await db.execute(
                _SELECT_CONVERSATIONS + " ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def get_by_conversation_id(
        conversation_id: str, *, device_id: str | EllipsisType | None = ..., history_scope: str | None = None
    ) -> list[dict[str, Any]]:
        """Admin detail omits both filters. Runtime reads pass a scope and an explicit device ID or None."""
        query = _SELECT_CONVERSATIONS + " WHERE conversation_id = ?"
        params: list[str | None] = [conversation_id]
        if device_id is not ...:
            query += " AND device_id IS ?"
            params.append(device_id)
        if history_scope is not None:
            query += " AND history_scope = ?"
            params.append(history_scope)
        async with get_db_read() as db:
            cursor = await db.execute(query + " ORDER BY created_at", params)
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def search(
        agent_id: str | None = None,
        search_text: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        page: int = 1,
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if agent_id:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if search_text:
            conditions.append("(user_text LIKE ? OR response_text LIKE ?)")
            like = f"%{search_text}%"
            params.extend([like, like])
        if start_date:
            conditions.append("created_at >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("created_at <= ?")
            params.append(end_date)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        offset = (page - 1) * per_page
        params.extend([per_page, offset])

        async with get_db_read() as db:
            cursor = await db.execute(
                _SELECT_CONVERSATIONS + f" {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params,
            )
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def count(
        agent_id: str | None = None,
        search_text: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> int:
        conditions: list[str] = []
        params: list[Any] = []
        if agent_id:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if search_text:
            conditions.append("(user_text LIKE ? OR response_text LIKE ?)")
            like = f"%{search_text}%"
            params.extend([like, like])
        if start_date:
            conditions.append("created_at >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("created_at <= ?")
            params.append(end_date)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        async with get_db_read() as db:
            cursor = await db.execute(
                f"SELECT COUNT(*) FROM conversations {where}",
                params,
            )
            row = await cursor.fetchone()
            assert row is not None
            return row[0]
