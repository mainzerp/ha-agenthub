"""Database isolation of private history for a shared conversation ID."""

from contextlib import asynccontextmanager

import aiosqlite
import pytest

from app.db.repositories import conversation
from app.db.repositories.conversation import ConversationRepository
from app.db.schema._migrations import MIGRATIONS
from app.db.schema._tables import _create_tables


@pytest.mark.asyncio
async def test_upgrade_preserves_unattributed_turns_without_guessing_the_speaker():
    async with aiosqlite.connect(":memory:") as db:
        await db.executescript("""
            CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
            INSERT INTO schema_version VALUES (60);
            CREATE TABLE conversations (conversation_id TEXT, user_id TEXT, device_id TEXT, user_text TEXT);
            INSERT INTO conversations VALUES ('shared', 'account', 'kitchen', 'private');
        """)
        migrate = dict(MIGRATIONS)[61]
        await migrate(db)
        await migrate(db)
        cursor = await db.execute("SELECT MAX(version) FROM schema_version")
        assert await cursor.fetchone() == (61,)
        cursor = await db.execute("SELECT user_text, user_id, device_id, history_scope FROM conversations")
        assert await cursor.fetchall() == [("private", "account", "kitchen", None)]


@pytest.mark.asyncio
async def test_history_requires_both_device_and_identity_and_keeps_scope_internal(monkeypatch):
    async with aiosqlite.connect(":memory:") as db:
        db.row_factory = aiosqlite.Row
        await _create_tables(db)

        @asynccontextmanager
        async def connection():
            yield db

        monkeypatch.setattr(conversation, "get_db_read", connection)
        monkeypatch.setattr(conversation, "get_db_write", connection)
        for text, device, scope in (
            ("legacy", "kitchen", None),
            ("guest", "kitchen", "anonymous"),
            ("first", "kitchen", "speaker-1"),
            ("second", "kitchen", "speaker-2"),
            ("elsewhere", "office", "speaker-1"),
            ("unassigned", None, "speaker-1"),
        ):
            await ConversationRepository.insert(
                "shared", text, user_id="account", device_id=device, history_scope=scope, action_executed=text
            )

        history = ConversationRepository.get_by_conversation_id
        for device, scope, expected in (
            ("kitchen", "speaker-1", ["first"]),
            ("kitchen", "speaker-2", ["second"]),
            ("kitchen", "anonymous", ["guest"]),
            ("kitchen", "unknown", []),
            (None, "speaker-1", ["unassigned"]),
        ):
            rows = await history("shared", device_id=device, history_scope=scope)
            assert [row["user_text"] for row in rows] == expected
            assert [row["action_executed"] for row in rows] == expected

        for rows in (
            await history("shared"),
            await ConversationRepository.list_recent(),
            await ConversationRepository.search(),
        ):
            assert len(rows) == 6
            assert all("history_scope" not in row for row in rows)
