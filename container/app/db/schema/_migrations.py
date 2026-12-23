"""Incremental schema migrations.

The historical linear ``if current_version < N:`` ladder has been
refactored into an ordered registry of ``(version, migration_callable)``
tuples. The runtime behaviour is identical to the previous ladder: the
current schema version is read once, then every migration whose version
is greater than the current version is applied in ascending order. Each
migration callable is responsible for recording its own version marker
via ``INSERT OR IGNORE INTO schema_version (version) VALUES (N)``.

Before the init transaction starts, :func:`_prepare_migrations` refuses to
run against a database whose recorded schema version is newer than
:data:`LATEST_SCHEMA_VERSION` (downgrade guard) and, when migrations are
pending on an existing database, writes a consistent ``VACUUM INTO``
snapshot to ``<db dir>/backups/`` (newest :data:`SNAPSHOT_RETENTION` kept).
"""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from app.db.schema import _column_exists
from app.db.schema._tables import (
    SATELLITE_PROFILES_DDL,
    USER_FACTS_DDL,
    USER_PREFERENCES_DDL,
    VOICE_TURNS_DDL,
    VOICE_TURNS_INDEXES,
)
from app.defaults import (
    AI_TASK_HELPER_AGENT_CONFIGS,
    CACHE_DEFAULTS,
    PRESENCE_AGENT_CONFIG,
    PRESENCE_AGENT_VISIBILITY_RULES,
    VOICE_AUDIO_RETENTION_DESCRIPTION,
    VOICE_DEFAULTS,
    VOICE_KEEP_AUDIO_DESCRIPTION,
    VOICE_WAKE_WORDS_DESCRIPTION,
)

logger = logging.getLogger(__name__)


async def _migrate_to_2(db: aiosqlite.Connection) -> None:
    # Migration 2: Lower default temperature for action-oriented agents
    await db.execute("""
        UPDATE agent_configs
        SET temperature = 0.2
        WHERE agent_id IN (
            'light-agent', 'music-agent', 'timer-agent',
            'climate-agent', 'media-agent', 'scene-agent',
            'automation-agent', 'security-agent'
        )
        AND temperature = 0.7
    """)
    await db.execute("""
        UPDATE agent_configs
        SET temperature = 0.5
        WHERE agent_id = 'general-agent'
        AND temperature = 0.7
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (2)")


async def _migrate_to_3(db: aiosqlite.Connection) -> None:
    # Migration 3: Increase light-agent max_tokens and default timeout
    await db.execute("""
        UPDATE agent_configs
        SET max_tokens = 512
        WHERE agent_id = 'light-agent'
        AND max_tokens = 256
    """)
    await db.execute("""
        UPDATE settings
        SET value = '10'
        WHERE key = 'a2a.default_timeout'
        AND value = '5'
    """)
    await db.execute("""
        UPDATE agent_configs
        SET max_tokens = 512
        WHERE agent_id = 'music-agent'
        AND max_tokens = 256
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (3)")


async def _migrate_to_4(db: aiosqlite.Connection) -> None:
    # Migration 4: Seed default entity visibility rules for agents with zero rules
    agents_with_defaults = {
        "light-agent": ["light", "switch"],
        "music-agent": ["media_player"],
        "climate-agent": ["climate"],
        "media-agent": ["media_player"],
        "scene-agent": ["scene"],
        "automation-agent": ["automation"],
        "security-agent": ["alarm_control_panel", "lock"],
    }

    for agent_id, domains in agents_with_defaults.items():
        cursor = await db.execute(
            "SELECT COUNT(*) FROM entity_visibility_rules WHERE agent_id = ?",
            (agent_id,),
        )
        row = await cursor.fetchone()
        if row and row[0] == 0:
            for domain in domains:
                await db.execute(
                    "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
                    (agent_id, "domain_include", domain),
                )

    # Migrate legacy rule_types
    await db.execute("UPDATE entity_visibility_rules SET rule_type = 'entity_include' WHERE rule_type = 'entity'")
    await db.execute("UPDATE entity_visibility_rules SET rule_type = 'domain_include' WHERE rule_type = 'domain'")
    await db.execute("UPDATE entity_visibility_rules SET rule_type = 'area_include' WHERE rule_type = 'area'")

    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (4)")


async def _migrate_to_5(db: aiosqlite.Connection) -> None:
    # Migration 5: Increase rewrite-agent max_tokens from 128 to 512
    await db.execute("""
        UPDATE agent_configs
        SET max_tokens = 512
        WHERE agent_id = 'rewrite-agent'
        AND max_tokens IN (128, 256)
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (5)")


async def _migrate_to_6(db: aiosqlite.Connection) -> None:
    # Migration 6: Upgrade timer/scene/automation agents to ActionableAgent
    # Increase max_tokens from 256 to 512
    await db.execute("""
        UPDATE agent_configs
        SET max_tokens = 512
        WHERE agent_id IN ('timer-agent', 'scene-agent', 'automation-agent')
        AND max_tokens = 256
    """)
    # Add timer-agent visibility rules
    await db.execute(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        ("timer-agent", "domain_include", "timer"),
    )
    await db.execute(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        ("timer-agent", "domain_include", "input_datetime"),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (6)")


async def _migrate_to_7(db: aiosqlite.Connection) -> None:
    # Migration 7: Upgrade media-agent to ActionableAgent
    # Increase max_tokens from 256 to 512
    await db.execute("""
        UPDATE agent_configs
        SET max_tokens = 512
        WHERE agent_id = 'media-agent'
        AND max_tokens = 256
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (7)")


async def _migrate_to_8(db: aiosqlite.Connection) -> None:
    # Migration 8: Timer agent extensions -- add visibility for notification, media_player, calendar
    new_rules = [
        ("timer-agent", "domain_include", "persistent_notification"),
        ("timer-agent", "domain_include", "media_player"),
        ("timer-agent", "domain_include", "calendar"),
    ]
    await db.executemany(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        new_rules,
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (8)")


async def _migrate_to_9(db: aiosqlite.Connection) -> None:
    # Migration 9: Add conversation_turns column to trace_summary
    try:
        await db.execute("ALTER TABLE trace_summary ADD COLUMN conversation_turns TEXT")
    except aiosqlite.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            logger.error("Migration failed adding column conversation_turns: %s", e)
            raise
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (9)")


async def _migrate_to_10(db: aiosqlite.Connection) -> None:
    # Migration 10: Increase max_tokens to prevent response truncation
    await db.execute("""
        UPDATE agent_configs SET max_tokens = 1024
        WHERE max_tokens IN (256, 512)
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (10)")


async def _migrate_to_11(db: aiosqlite.Connection) -> None:
    # Migration 11: Add reasoning_effort column to agent_configs
    try:
        await db.execute("ALTER TABLE agent_configs ADD COLUMN reasoning_effort TEXT")
    except aiosqlite.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            logger.error("Migration failed adding column reasoning_effort: %s", e)
            raise
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (11)")


async def _migrate_to_12(db: aiosqlite.Connection) -> None:
    # Migration 12: Send device mappings for send-agent
    await db.execute("""
        CREATE TABLE IF NOT EXISTS send_device_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            device_type TEXT NOT NULL CHECK(device_type IN ('notify', 'tts')),
            ha_service_target TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (12)")


async def _migrate_to_13(db: aiosqlite.Connection) -> None:
    # Migration 13: Add end_time column to trace_spans
    try:
        await db.execute("ALTER TABLE trace_spans ADD COLUMN end_time TEXT")
    except aiosqlite.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            logger.error("Migration failed adding column end_time: %s", e)
            raise
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (13)")


async def _migrate_to_14(db: aiosqlite.Connection) -> None:
    # Migration 14: Ensure device_class_include rules exist for all agents
    dc_rules = [
        # climate-agent sensor filtering
        ("climate-agent", "device_class_include", "temperature"),
        ("climate-agent", "device_class_include", "humidity"),
        ("climate-agent", "device_class_include", "pressure"),
        ("climate-agent", "device_class_include", "dew_point"),
        ("climate-agent", "device_class_include", "atmospheric_pressure"),
        ("climate-agent", "device_class_include", "moisture"),
        ("climate-agent", "device_class_include", "precipitation_intensity"),
        ("climate-agent", "device_class_include", "wind_speed"),
        ("climate-agent", "device_class_include", "wind_direction"),
        # security-agent sensor filtering
        ("security-agent", "device_class_include", "motion"),
        ("security-agent", "device_class_include", "occupancy"),
        ("security-agent", "device_class_include", "door"),
        ("security-agent", "device_class_include", "window"),
        ("security-agent", "device_class_include", "tamper"),
        ("security-agent", "device_class_include", "vibration"),
        ("security-agent", "device_class_include", "smoke"),
        ("security-agent", "device_class_include", "gas"),
        ("security-agent", "device_class_include", "carbon_monoxide"),
        ("security-agent", "device_class_include", "doorbell"),
        ("security-agent", "device_class_include", "opening"),
        ("security-agent", "device_class_include", "safety"),
        # light-agent sensor filtering
        ("light-agent", "device_class_include", "illuminance"),
    ]
    await db.executemany(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        dc_rules,
    )
    # Also ensure domain_include sensor rules exist for agents that need device_class filtering
    sensor_domain_rules = [
        ("climate-agent", "domain_include", "sensor"),
        ("security-agent", "domain_include", "sensor"),
        ("security-agent", "domain_include", "binary_sensor"),
        ("light-agent", "domain_include", "sensor"),
    ]
    await db.executemany(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        sensor_domain_rules,
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (14)")


async def _migrate_to_15(db: aiosqlite.Connection) -> None:
    # Migration 15: Add weather domain visibility for climate-agent
    await db.execute(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        ("climate-agent", "domain_include", "weather"),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (15)")


async def _migrate_to_16(db: aiosqlite.Connection) -> None:
    # Migration 16 (0.18.6, FLOW-CTX-1): record the originating
    # satellite + area on every trace_summary so the dashboard
    # can show "Kitchen Satellite / Kitchen" next to each
    # conversation instead of an opaque device_id UUID.
    cursor = await db.execute("PRAGMA table_info(trace_summary)")
    existing_columns = {row[1] for row in await cursor.fetchall()}
    for column in ("device_id", "area_id", "device_name", "area_name"):
        if column not in existing_columns:
            await db.execute(f"ALTER TABLE trace_summary ADD COLUMN {column} TEXT")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (16)")


async def _migrate_to_17(db: aiosqlite.Connection) -> None:
    # Migration 17 (0.22.0): lower default entity_matching.confidence_threshold
    # from 0.75 to 0.60. Idempotent: only updates rows still on the old default,
    # preserving any admin customizations.
    await db.execute(
        """
        UPDATE settings
        SET value = '0.60'
        WHERE key = 'entity_matching.confidence_threshold'
          AND value = '0.75'
        """
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (17)")


async def _migrate_to_18(db: aiosqlite.Connection) -> None:
    # Migration 18 (0.23.0): create the on-demand query_synonym_cache
    # table used by the language-agnostic entity matcher to cache
    # LLM-produced expansions of cold query tokens. The table is
    # created EMPTY -- there is intentionally NO seed data for any
    # language. Entries are added organically when matcher misses
    # trigger a single LLM expansion call.
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS query_synonym_cache (
            token TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT '',
            expansions TEXT NOT NULL DEFAULT '[]',
            created_at INTEGER NOT NULL,
            last_used_at INTEGER NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (token, language)
        )
        """
    )
    await db.execute("CREATE INDEX IF NOT EXISTS ix_query_synonym_cache_last_used ON query_synonym_cache(last_used_at)")
    # Switch the embedding default to a multilingual model on
    # databases that still carry the old English-only default.
    # Admin overrides are preserved.
    await db.execute(
        """
        UPDATE settings
        SET value = 'intfloat/multilingual-e5-small'
        WHERE key = 'embedding.local_model'
          AND value = 'all-MiniLM-L6-v2'
        """
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (18)")


async def _migrate_to_19(db: aiosqlite.Connection) -> None:
    # Migration 19 (0.26.0): create the AgentHub-managed timer
    # scheduler table and remove the obsolete timer-agent visibility
    # seed for the HA timer.* domain. AgentHub no longer touches HA
    # timer.* helpers; it owns timer state internally.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS scheduled_timers (
            id TEXT PRIMARY KEY,
            logical_name TEXT NOT NULL,
            kind TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            fires_at INTEGER NOT NULL,
            duration_seconds INTEGER NOT NULL,
            origin_device_id TEXT,
            origin_area TEXT,
            payload_json TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending',
            fired_at INTEGER,
            cancelled_at INTEGER
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_scheduled_timers_state_fires_at ON scheduled_timers(state, fires_at)"
    )
    await db.execute("CREATE INDEX IF NOT EXISTS idx_scheduled_timers_logical_name ON scheduled_timers(logical_name)")
    await db.execute(
        "DELETE FROM entity_visibility_rules "
        "WHERE agent_id = 'timer-agent' AND rule_type = 'domain_include' AND rule_value = 'timer'"
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (19)")


async def _migrate_to_20(db: aiosqlite.Connection) -> None:
    # Migration 20 (0.31.0): align the persisted cache setting
    # descriptions with the current routing-cache/action-cache model
    # without renaming the legacy cache.response.* keys.
    await db.executemany(
        """
        UPDATE settings
        SET description = ?
        WHERE key = ? AND description = ?
        """,
        [
            (
                "Action cache hit threshold (legacy key name: cache.response.threshold)",
                "cache.response.threshold",
                "Response cache hit threshold",
            ),
            (
                "Action cache partial match threshold (legacy key name: cache.response.partial_threshold)",
                "cache.response.partial_threshold",
                "Response cache partial match threshold",
            ),
            (
                "Action cache max entries (LRU eviction; legacy key name: cache.response.max_entries)",
                "cache.response.max_entries",
                "Response cache max entries (LRU eviction)",
            ),
            (
                "Enable action cache storage (legacy key name: cache.response.enabled)",
                "cache.response.enabled",
                "Enable response cache storage",
            ),
        ],
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (20)")


async def _migrate_to_21(db: aiosqlite.Connection) -> None:
    # Migration 21 (1.0.0): persist wake-briefing alarm flags explicitly.
    try:
        await db.execute("ALTER TABLE scheduled_timers ADD COLUMN briefing INTEGER NOT NULL DEFAULT 0")
    except aiosqlite.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            logger.error("Migration failed adding column briefing: %s", e)
            raise
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (21)")


async def _migrate_to_22(db: aiosqlite.Connection) -> None:
    # Migration 22 (1.2.0): MCP transport "http" was removed.
    # Rewrite any legacy rows so the registry only sees stdio/sse.
    await db.execute("UPDATE mcp_servers SET transport = 'sse' WHERE transport = 'http'")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (22)")


async def _migrate_to_23(db: aiosqlite.Connection) -> None:
    # Migration 23 (1.3.0): canonicalize cache settings to cache.action.*
    # and cache.routing.semantic_threshold.
    await db.executemany(
        """
        INSERT OR IGNORE INTO settings (key, value, value_type, category, description, updated_at)
        SELECT ?, value, value_type, category, ?, updated_at
        FROM settings
        WHERE key = ?
        """,
        [
            (
                "cache.routing.semantic_threshold",
                "Routing cache semantic hit threshold",
                "cache.routing.threshold",
            ),
            (
                "cache.action.enabled",
                "Enable action cache lookup and storage",
                "cache.response.enabled",
            ),
            (
                "cache.action.semantic_threshold",
                "Action cache semantic hit threshold",
                "cache.response.threshold",
            ),
            (
                "cache.action.max_entries",
                "Action cache max entries (LRU eviction)",
                "cache.response.max_entries",
            ),
        ],
    )
    await db.executemany(
        "DELETE FROM settings WHERE key = ?",
        [
            ("cache.routing.threshold",),
            ("cache.response.enabled",),
            ("cache.response.threshold",),
            ("cache.response.partial_threshold",),
            ("cache.response.max_entries",),
        ],
    )
    await db.executemany(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description, updated_at) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
        [
            (
                "cache.enabled",
                "true" if CACHE_DEFAULTS["cache.enabled"] else "false",
                "bool",
                "cache",
                "Enable cache lookups and writes globally",
            ),
            (
                "cache.compound_utterance_bypass",
                "true" if CACHE_DEFAULTS["cache.compound_utterance_bypass"] else "false",
                "bool",
                "cache",
                "Bypass cache lookup for structurally compound utterances",
            ),
            (
                "cache.routing.enabled",
                "true" if CACHE_DEFAULTS["cache.routing.enabled"] else "false",
                "bool",
                "cache",
                "Enable routing cache lookup and storage",
            ),
            (
                "cache.routing.semantic_threshold",
                str(CACHE_DEFAULTS["cache.routing.semantic_threshold"]),
                "float",
                "cache",
                "Routing cache semantic hit threshold",
            ),
            (
                "cache.routing.max_entries",
                str(CACHE_DEFAULTS["cache.routing.max_entries"]),
                "int",
                "cache",
                "Routing cache max entries (LRU eviction)",
            ),
            (
                "cache.action.enabled",
                "true" if CACHE_DEFAULTS["cache.action.enabled"] else "false",
                "bool",
                "cache",
                "Enable action cache lookup and storage",
            ),
            (
                "cache.action.semantic_threshold",
                str(CACHE_DEFAULTS["cache.action.semantic_threshold"]),
                "float",
                "cache",
                "Action cache semantic hit threshold",
            ),
            (
                "cache.action.max_entries",
                str(CACHE_DEFAULTS["cache.action.max_entries"]),
                "int",
                "cache",
                "Action cache max entries (LRU eviction)",
            ),
        ],
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (23)")


async def _migrate_to_24(db: aiosqlite.Connection) -> None:
    # Migration 24: Seed cache LRU policy settings (early-eviction trigger,
    # eviction sweep interval). Both lift previously hardcoded constants in
    # _base_cache.py into runtime settings.
    await db.executemany(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description, updated_at) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
        [
            (
                "cache.lru.trigger_fraction",
                str(CACHE_DEFAULTS["cache.lru.trigger_fraction"]),
                "float",
                "cache",
                "Fraction of max_entries that triggers early LRU eviction",
            ),
            (
                "cache.lru.eviction_interval",
                str(CACHE_DEFAULTS["cache.lru.eviction_interval"]),
                "int",
                "cache",
                "Number of store operations between LRU eviction sweeps",
            ),
        ],
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (24)")


async def _migrate_to_25(db: aiosqlite.Connection) -> None:
    # Migration 25: Calendar user mappings and reminder state tables
    await db.execute("""
        CREATE TABLE IF NOT EXISTS calendar_user_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            phonetic_key TEXT,
            calendar_entity_ids_json TEXT NOT NULL DEFAULT '[]',
            reminder_offsets_json TEXT NOT NULL DEFAULT '[1440, 60, 15]',
            is_default_user INTEGER NOT NULL DEFAULT 0,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS calendar_reminder_state (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_uid TEXT NOT NULL,
            calendar_entity_id TEXT NOT NULL,
            user_mapping_id INTEGER NOT NULL,
            offset_minutes INTEGER NOT NULL,
            fired_at INTEGER NOT NULL,
            UNIQUE(event_uid, calendar_entity_id, user_mapping_id, offset_minutes)
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_calendar_user_mappings_normalized ON calendar_user_mappings(normalized_name)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_calendar_user_mappings_phonetic ON calendar_user_mappings(phonetic_key)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_calendar_reminder_state_event ON calendar_reminder_state(event_uid, calendar_entity_id)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_calendar_reminder_state_user ON calendar_reminder_state(user_mapping_id)"
    )
    await db.execute(
        "INSERT OR IGNORE INTO agent_configs (agent_id, enabled, model, timeout, max_iterations, temperature, max_tokens, description) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("calendar-agent", 0, "openrouter/openai/gpt-4o-mini", 5, 3, 0.2, 1024, "Calendar event management"),
    )
    await db.execute(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        ("calendar-agent", "domain_include", "calendar"),
    )
    await db.executemany(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description, updated_at) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
        [
            (
                "calendar.reminder_injection.enabled",
                "true",
                "bool",
                "calendar",
                "Enable proactive calendar reminder injection into orchestrator responses",
            ),
            (
                "calendar.reminder_injection.offsets",
                "[1440, 60, 15]",
                "json",
                "calendar",
                "Reminder offset markers in minutes (comma-separated)",
            ),
            (
                "calendar.reminder_injection.lookahead_hours",
                "24",
                "int",
                "calendar",
                "How many hours ahead to look for upcoming calendar events",
            ),
        ],
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (25)")


async def _migrate_to_26(db: aiosqlite.Connection) -> None:
    # Migration 26: Add person_entity_id to send_device_mappings and calendar_user_mappings
    if not await _column_exists(db, "send_device_mappings", "person_entity_id"):
        await db.execute("ALTER TABLE send_device_mappings ADD COLUMN person_entity_id TEXT")
    if not await _column_exists(db, "calendar_user_mappings", "person_entity_id"):
        await db.execute("ALTER TABLE calendar_user_mappings ADD COLUMN person_entity_id TEXT")
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_send_device_mappings_person ON send_device_mappings(person_entity_id)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_calendar_user_mappings_person ON calendar_user_mappings(person_entity_id)"
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (26)")


async def _migrate_to_27(db: aiosqlite.Connection) -> None:
    # Migration 27: Add is_universal flag to calendar_entity_settings
    if not await _column_exists(db, "calendar_entity_settings", "is_universal"):
        await db.execute("ALTER TABLE calendar_entity_settings ADD COLUMN is_universal INTEGER NOT NULL DEFAULT 0")
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_calendar_entity_settings_universal ON calendar_entity_settings(is_universal)"
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (27)")


async def _migrate_to_28(db: aiosqlite.Connection) -> None:
    # Migration 28: Add lists-agent config and visibility rules
    await db.execute(
        "INSERT OR IGNORE INTO agent_configs (agent_id, enabled, model, timeout, max_iterations, temperature, max_tokens, description) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("lists-agent", 0, "openrouter/openai/gpt-4o-mini", 5, 3, 0.2, 1024, "Todo and shopping list management"),
    )
    await db.execute(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        ("lists-agent", "domain_include", "todo"),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (28)")


async def _migrate_to_29(db: aiosqlite.Connection) -> None:
    # Migration 29: Remove dead timer-agent visibility rules for input_datetime and calendar
    await db.execute(
        "DELETE FROM entity_visibility_rules WHERE agent_id = ? AND rule_type = ? AND rule_value IN (?, ?)",
        ("timer-agent", "domain_include", "input_datetime", "calendar"),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (29)")


async def _migrate_to_30(db: aiosqlite.Connection) -> None:
    # Migration 30: Add voice_followup column to trace_summary
    try:
        await db.execute("ALTER TABLE trace_summary ADD COLUMN voice_followup INTEGER DEFAULT 0")
    except aiosqlite.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            logger.error("Migration failed adding column voice_followup: %s", e)
            raise
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (30)")


async def _migrate_to_31(db: aiosqlite.Connection) -> None:
    # Migration 31: Add visibility rules for new cover-agent, vacuum-agent,
    # and extend climate-agent with fan and humidifier domains.
    new_rules = [
        ("cover-agent", "domain_include", "cover"),
        ("vacuum-agent", "domain_include", "vacuum"),
        ("climate-agent", "domain_include", "fan"),
        ("climate-agent", "domain_include", "humidifier"),
    ]
    await db.executemany(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        new_rules,
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (31)")


async def _migrate_to_32(db: aiosqlite.Connection) -> None:
    # Migration 32: Add agent configs for cover-agent and vacuum-agent,
    # and update climate-agent description to include fans and humidifiers.
    new_configs = [
        ("cover-agent", 0, "openrouter/openai/gpt-4o-mini", 5, 3, 0.2, 1024, "Cover and blind control"),
        ("vacuum-agent", 0, "openrouter/openai/gpt-4o-mini", 5, 3, 0.2, 1024, "Robot vacuum control"),
    ]
    await db.executemany(
        "INSERT OR IGNORE INTO agent_configs (agent_id, enabled, model, timeout, max_iterations, temperature, max_tokens, description) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        new_configs,
    )
    await db.execute(
        "UPDATE agent_configs SET description = ? WHERE agent_id = ?",
        ("Climate, HVAC, fans, and humidifiers", "climate-agent"),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (32)")


async def _migrate_to_33(db: aiosqlite.Connection) -> None:
    # Migration 33: Seed custom_openai_provider settings for custom OpenAI-compatible providers.
    await db.executemany(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description, updated_at) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
        [
            (
                "custom_openai_provider.name",
                "",
                "string",
                "llm",
                "Custom OpenAI provider name",
            ),
            (
                "custom_openai_provider.base_url",
                "",
                "string",
                "llm",
                "Custom OpenAI provider base URL",
            ),
            (
                "custom_openai_provider.headers",
                "{}",
                "json",
                "llm",
                "Custom OpenAI provider extra headers",
            ),
        ],
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (33)")


async def _migrate_to_34(db: aiosqlite.Connection) -> None:
    # Migration 34: Bump filler-agent max_tokens from 50 to 1024.
    # The old default (50) caused finish_reason=length and empty responses.
    await db.execute("""
        UPDATE agent_configs SET max_tokens = 1024
        WHERE agent_id = 'filler-agent' AND max_tokens < 1024
    """)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (34)")


async def _migrate_to_35(db: aiosqlite.Connection) -> None:
    # Migration 35: Persistent cache validator run history.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS cache_validator_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scanned INTEGER NOT NULL DEFAULT 0,
            inconsistent INTEGER NOT NULL DEFAULT 0,
            corrected INTEGER NOT NULL DEFAULT 0,
            deleted INTEGER NOT NULL DEFAULT 0,
            errors INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_cache_validator_runs_started_at ON cache_validator_runs(started_at)"
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (35)")


async def _migrate_to_36(db: aiosqlite.Connection) -> None:
    # Migration 36: Add conversation_id index on trace_summary for
    # dashboard per-conversation lookups.
    await db.execute("CREATE INDEX IF NOT EXISTS idx_trace_summary_conversation_id ON trace_summary(conversation_id)")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (36)")


async def _migrate_to_37(db: aiosqlite.Connection) -> None:
    # Migration 37: Add per-custom-agent timeout configuration.
    if not await _column_exists(db, "custom_agents", "timeout_sec"):
        await db.execute("ALTER TABLE custom_agents ADD COLUMN timeout_sec INTEGER")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (37)")


async def _migrate_to_38(db: aiosqlite.Connection) -> None:
    # Migration 38: Add verbatim_terms column to trace_summary for entity extraction display.
    if not await _column_exists(db, "trace_summary", "verbatim_terms"):
        await db.execute("ALTER TABLE trace_summary ADD COLUMN verbatim_terms TEXT")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (38)")


async def _migrate_to_39(db: aiosqlite.Connection) -> None:
    # Migration 39: Add cache_hit_type column to trace_summary to distinguish
    # cache-hit turns (action_hit / routing_hit / routing_invalid / miss) in the list view.
    if not await _column_exists(db, "trace_summary", "cache_hit_type"):
        await db.execute("ALTER TABLE trace_summary ADD COLUMN cache_hit_type TEXT")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (39)")


async def _migrate_to_40(db: aiosqlite.Connection) -> None:
    # Migration 40: Session memory. Per-user attribution on conversations
    # (NULL = anonymous bucket) plus the relational metadata tables for the
    # session-memory feature. The turn vectors live in the dedicated
    # session_memory.db sqlite-vec sidecar, not in the main DB. Dual-DDL
    # convention: the same CREATE TABLE statements exist in _tables.py so
    # fresh DBs that skip migrations still have the tables.
    if not await _column_exists(db, "conversations", "user_id"):
        await db.execute("ALTER TABLE conversations ADD COLUMN user_id TEXT")
    await db.execute("""
        CREATE TABLE IF NOT EXISTS memory_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL UNIQUE,
            user_id TEXT,
            summary_text TEXT,
            turn_count INTEGER NOT NULL DEFAULT 0,
            first_turn_at INTEGER,
            last_turn_at INTEGER,
            language TEXT,
            source TEXT,
            created_at INTEGER,
            updated_at INTEGER
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS memory_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            conversation_row_id INTEGER NOT NULL,
            user_id TEXT,
            vec_rowid INTEGER,
            embedding_model TEXT,
            embedding_dim INTEGER,
            created_at INTEGER
        )
    """)
    await db.execute("CREATE INDEX IF NOT EXISTS idx_memory_sessions_user ON memory_sessions(user_id)")
    await db.execute("CREATE INDEX IF NOT EXISTS idx_memory_turns_session ON memory_turns(session_id)")
    await db.execute("CREATE INDEX IF NOT EXISTS idx_memory_turns_user ON memory_turns(user_id)")
    await db.execute("CREATE INDEX IF NOT EXISTS idx_memory_turns_convrow ON memory_turns(conversation_row_id)")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (40)")


async def _migrate_to_41(db: aiosqlite.Connection) -> None:
    # Migration 41: switch the default local embedding model from
    # multilingual-e5-small (384d) to multilingual-e5-base (768d).
    # Admin overrides are preserved: only databases still carrying the
    # old default are flipped. The dimension update runs first and is
    # guarded by an EXISTS check on the old model so an admin who
    # overrode the model to another 384d model keeps their dimension.
    await db.execute(
        """
        UPDATE settings
        SET value = '768'
        WHERE key = 'embedding.dimension'
          AND value = '384'
          AND EXISTS (
              SELECT 1 FROM settings s2
              WHERE s2.key = 'embedding.local_model'
                AND s2.value = 'intfloat/multilingual-e5-small'
          )
        """
    )
    await db.execute(
        """
        UPDATE settings
        SET value = 'intfloat/multilingual-e5-base'
        WHERE key = 'embedding.local_model'
          AND value = 'intfloat/multilingual-e5-small'
        """
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (41)")


async def _migrate_to_42(db: aiosqlite.Connection) -> None:
    # Migration 42 (ENTITY_RESOLUTION_REWORK): the embedding signal was
    # removed from entity matching (embeddings stay for the routing cache
    # and memory). Delete the stale weight row; the matcher no longer reads
    # it either way.
    await db.execute("DELETE FROM entity_matching_config WHERE key = 'weight.embedding'")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (42)")


async def _migrate_to_43(db: aiosqlite.Connection) -> None:
    # Migration 43: Per-entry audit trail for cache validator runs.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS cache_validator_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES cache_validator_runs(id),
            entry_id TEXT NOT NULL,
            query_text TEXT NOT NULL,
            language TEXT NOT NULL,
            agent_id TEXT,
            service TEXT,
            entity_id TEXT,
            verdict TEXT NOT NULL,
            llm_verdict TEXT,
            old_response_text TEXT,
            new_response_text TEXT,
            old_original_response_text TEXT,
            new_original_response_text TEXT,
            deleted INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)
    await db.execute("CREATE INDEX IF NOT EXISTS idx_cache_validator_audit_run_id ON cache_validator_audit(run_id)")
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_cache_validator_audit_created_at ON cache_validator_audit(created_at)"
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (43)")


async def _migrate_to_44(db: aiosqlite.Connection) -> None:
    # Migration 44: run the rewrite agent with reasoning effort "none" by
    # default so a reasoning-capable model does not spend its short timeout
    # on thinking. Only rows still on Default (NULL or empty) are changed;
    # an explicit admin choice is preserved.
    await db.execute(
        """
        UPDATE agent_configs
        SET reasoning_effort = 'none'
        WHERE agent_id = 'rewrite-agent'
          AND (reasoning_effort IS NULL OR reasoning_effort = '')
        """
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (44)")


async def _migrate_to_45(db: aiosqlite.Connection) -> None:
    # Migration 45: users seen on external chat clients (Open WebUI via the
    # OpenAI-compatible API) and their optional Home Assistant user mapping.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS external_user_mappings (
            source TEXT NOT NULL,
            external_user_id TEXT NOT NULL,
            display_name TEXT,
            email TEXT,
            ha_user_id TEXT,
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (source, external_user_id)
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_external_user_mappings_ha_user ON external_user_mappings(ha_user_id)"
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (45)")


# Domains the timer agent must see by default: AlarmMonitor rings a labelled
# ``input_datetime`` helper only when it is visible to ``timer-agent``, and
# timer/alarm announcements skip ``assist_satellite`` targets invisible to it.
# Migration 29 removed the ``input_datetime`` include and ``assist_satellite``
# was never included, so default installs needed these rules restored.
_TIMER_AGENT_RESTORED_DOMAINS: tuple[str, ...] = ("input_datetime", "assist_satellite")


async def _migrate_to_46(db: aiosqlite.Connection) -> None:
    # Migration 46: restore the timer-agent default visibility for alarm
    # helpers and announcement satellites.
    #
    # Visibility semantics (app/entity/visibility.py): an agent without any
    # rules sees every entity, and an agent with rules but no
    # ``domain_include`` rule is not restricted by domain at all. Adding an
    # include to such an agent would RESTRICT it to the included domains, so
    # the rules are only added when timer-agent already has at least one
    # ``domain_include`` rule (its default allow-list). A domain the admin
    # deliberately excluded via ``domain_exclude`` is left alone.
    cursor = await db.execute(
        "SELECT rule_type, rule_value FROM entity_visibility_rules WHERE agent_id = ?",
        ("timer-agent",),
    )
    rows = await cursor.fetchall()
    has_domain_include = any(row[0] == "domain_include" for row in rows)
    excluded = {row[1] for row in rows if row[0] == "domain_exclude"}
    if has_domain_include:
        await db.executemany(
            "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
            [
                ("timer-agent", "domain_include", domain)
                for domain in _TIMER_AGENT_RESTORED_DOMAINS
                if domain not in excluded
            ],
        )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (46)")


async def _migrate_to_47(db: aiosqlite.Connection) -> None:
    # Migration 47: drop the dead ``rewrite.model`` / ``rewrite.temperature``
    # settings. The rewrite call always used the rewrite-agent's per-agent
    # LLM config, and GET/PUT /api/admin/rewrite/config now read and write
    # that config too, so the rows have no reader left.
    await db.executemany(
        "DELETE FROM settings WHERE key = ?",
        [("rewrite.model",), ("rewrite.temperature",)],
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (47)")


async def _migrate_to_48(db: aiosqlite.Connection) -> None:
    # Migration 48: lower the rewrite agent's default temperature from 0.8 to
    # 0.5 so small models follow the output-language rule more reliably. Only
    # rows still on the old seed default are changed; an explicit admin
    # choice is preserved.
    await db.execute(
        """
        UPDATE agent_configs
        SET temperature = 0.5
        WHERE agent_id = 'rewrite-agent'
          AND temperature = 0.8
        """
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (48)")


async def _migrate_to_49(db: aiosqlite.Connection) -> None:
    # Migration 49: voice profiles and enrollment samples for speaker
    # identification. Samples cascade with their profile.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS voice_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            ha_user_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS voice_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL REFERENCES voice_profiles(id) ON DELETE CASCADE,
            embedding BLOB NOT NULL,
            dim INTEGER NOT NULL,
            model TEXT NOT NULL,
            duration_s REAL,
            created_at TEXT NOT NULL
        )
    """)
    await db.execute("CREATE INDEX IF NOT EXISTS idx_voice_samples_profile_model ON voice_samples(profile_id, model)")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (49)")


async def _migrate_to_50(db: aiosqlite.Connection) -> None:
    # Migration 50: resolved requester name (HA person, else identified voice
    # speaker), the name's own source and the personalization identity
    # source on trace_summary, shown and searchable in the trace list.
    # Nullable; old rows stay NULL. Column-guarded, so re-running is a no-op.
    for column in ("user_name", "identity_source", "user_name_source"):
        if not await _column_exists(db, "trace_summary", column):
            await db.execute(f"ALTER TABLE trace_summary ADD COLUMN {column} TEXT")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (50)")


# Voice speaker-ID defaults changed in migration 51: (key, old default, new
# default). Only values still on the old default are updated.
_VOICE_DEFAULT_UPDATES_51: tuple[tuple[str, float, str], ...] = (
    ("voice.speaker_id.margin", 0.05, "0.12"),
    ("voice.speaker_id.min_duration_s", 1.5, "1.0"),
    ("voice.speaker_id.min_enroll_duration_s", 2.0, "1.5"),
)


async def _migrate_to_51(db: aiosqlite.Connection) -> None:
    # Migration 51: speaker-identification reliability. Adds the speech
    # seconds (after voice-activity trimming) to voice samples, moves the
    # voice defaults that live traces proved too permissive (margin 0.05 let
    # two enrolled speakers swap; durations now count speech, not silence)
    # and seeds the enrollment consistency guard. A value an admin changed
    # away from the old default is preserved. Idempotent: the column is
    # guarded, the updates only match old defaults, the seed is INSERT OR
    # IGNORE.
    if not await _column_exists(db, "voice_samples", "speech_s"):
        await db.execute("ALTER TABLE voice_samples ADD COLUMN speech_s REAL")
    for key, old_default, new_value in _VOICE_DEFAULT_UPDATES_51:
        cursor = await db.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = await cursor.fetchone()
        if row is None:
            continue
        try:
            current = float(row[0])
        except (TypeError, ValueError):
            continue
        if abs(current - old_default) < 1e-9:
            await db.execute("UPDATE settings SET value = ? WHERE key = ?", (new_value, key))
    await db.execute(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description) VALUES (?, ?, ?, ?, ?)",
        (
            "voice.speaker_id.enroll_min_similarity",
            "0.45",
            "float",
            "voice",
            "Minimum cosine similarity (0.0-1.0) of a new enrollment sample to the profile's existing samples",
        ),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (51)")


async def _migrate_to_52(db: aiosqlite.Connection) -> None:
    # Migration 52: LLM config rows for the AI-task helpers (POST /api/ai_task):
    # ``vision-agent`` describes image attachments, ``task-formatter`` builds
    # the structured JSON result. Internal helpers, never A2A routing targets.
    # Idempotent: INSERT OR IGNORE keeps an admin-edited row.
    await db.executemany(
        "INSERT OR IGNORE INTO agent_configs "
        "(agent_id, enabled, model, timeout, max_iterations, temperature, max_tokens, description) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        AI_TASK_HELPER_AGENT_CONFIGS,
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (52)")


async def _migrate_to_53(db: aiosqlite.Connection) -> None:
    # Migration 53: opt-in recording of voice turns for later assignment to a
    # voice profile (``voice_turns`` plus the ``keep_audio`` and
    # ``audio_retention_days`` settings, recording off by default).
    # Idempotent: IF NOT EXISTS DDL, INSERT OR IGNORE keeps admin values.
    await db.execute(VOICE_TURNS_DDL)
    for statement in VOICE_TURNS_INDEXES:
        await db.execute(statement)
    await db.executemany(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description) VALUES (?, ?, ?, ?, ?)",
        (
            (
                "voice.speaker_id.keep_audio",
                "true" if VOICE_DEFAULTS["voice.speaker_id.keep_audio"] else "false",
                "bool",
                "voice",
                VOICE_KEEP_AUDIO_DESCRIPTION,
            ),
            (
                "voice.speaker_id.audio_retention_days",
                str(VOICE_DEFAULTS["voice.speaker_id.audio_retention_days"]),
                "int",
                "voice",
                VOICE_AUDIO_RETENTION_DESCRIPTION,
            ),
        ),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (53)")


async def _migrate_to_54(db: aiosqlite.Connection) -> None:
    # Migration 54: presence-agent config row (disabled by default, opt-in)
    # and its visibility rules (person, device_tracker). Idempotent: INSERT
    # OR IGNORE keeps an admin-edited row and existing rules.
    await db.execute(
        "INSERT OR IGNORE INTO agent_configs "
        "(agent_id, enabled, model, timeout, max_iterations, temperature, max_tokens, description) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        PRESENCE_AGENT_CONFIG,
    )
    await db.executemany(
        "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
        PRESENCE_AGENT_VISIBILITY_RULES,
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (54)")


async def _migrate_to_55(db: aiosqlite.Connection) -> None:
    # Migration 55: media-agent shows a camera's live picture on a TV
    # (``play_camera`` -> ``camera.play_stream``), so the camera must be
    # visible to it. Same guard as migration 46: an agent without any
    # ``domain_include`` rule already sees every domain (adding one would
    # restrict it), and a domain the admin excluded stays excluded.
    cursor = await db.execute(
        "SELECT rule_type, rule_value FROM entity_visibility_rules WHERE agent_id = ?",
        ("media-agent",),
    )
    rows = await cursor.fetchall()
    has_domain_include = any(row[0] == "domain_include" for row in rows)
    excluded = {row[1] for row in rows if row[0] == "domain_exclude"}
    if has_domain_include and "camera" not in excluded:
        await db.execute(
            "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
            ("media-agent", "domain_include", "camera"),
        )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (55)")


async def _migrate_to_56(db: aiosqlite.Connection) -> None:
    # Migration 56: ``voice.wake_words`` setting (comma-separated wake phrases
    # stripped from the start of Home Assistant utterances, empty = off).
    # Idempotent: INSERT OR IGNORE keeps an admin-edited value.
    await db.execute(
        "INSERT OR IGNORE INTO settings (key, value, value_type, category, description) VALUES (?, ?, ?, ?, ?)",
        (
            "voice.wake_words",
            str(VOICE_DEFAULTS["voice.wake_words"]),
            "string",
            "voice",
            VOICE_WAKE_WORDS_DESCRIPTION,
        ),
    )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (56)")


# Voice speaker-ID settings calibrated for the ERes2Net speaker model
# (migration 57): (key, new value). Set unconditionally: values tuned for the
# previous CAM++ model, default or not, do not carry over to another
# embedding space. Keep in sync with VOICE_DEFAULTS (fresh installs).
_VOICE_MODEL_SWITCH_57: tuple[tuple[str, str], ...] = (
    ("voice.speaker_id.threshold", "0.45"),
    ("voice.speaker_id.margin", "0.15"),
    ("voice.speaker_id.enroll_min_similarity", "0.5"),
)


async def _migrate_to_57(db: aiosqlite.Connection) -> None:
    # Migration 57: the speaker model changed from CAM++ to ERes2Net, so
    # the similarity thresholds are reset to the values calibrated for the
    # new model, admin-edited values included. A missing row is left to the
    # settings defaults. Idempotent: a value already equal is not rewritten.
    for key, new_value in _VOICE_MODEL_SWITCH_57:
        cursor = await db.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = await cursor.fetchone()
        if row is None:
            continue
        try:
            unchanged = abs(float(row[0]) - float(new_value)) < 1e-9
        except (TypeError, ValueError):
            unchanged = False
        if unchanged:
            continue
        await db.execute("UPDATE settings SET value = ? WHERE key = ?", (new_value, key))
        logger.info("Migration 57: %s changed from %s to %s for the new speaker model", key, row[0], new_value)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (57)")


async def _migrate_to_58(db: aiosqlite.Connection) -> None:
    # Existing turns have no known origin and remain in the device-less scope.
    cursor = await db.execute("PRAGMA table_info(conversations)")
    if not any(row[1] == "device_id" for row in await cursor.fetchall()):
        await db.execute("ALTER TABLE conversations ADD COLUMN device_id TEXT")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (58)")


async def _migrate_to_59(db: aiosqlite.Connection) -> None:
    # Migration 59: per-satellite settings, one JSON profile per Home
    # Assistant device_id (``satellite_profiles``). Idempotent: IF NOT EXISTS.
    await db.execute(SATELLITE_PROFILES_DDL)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (59)")


async def _migrate_to_60(db: aiosqlite.Connection) -> None:
    # Add satellite timer lists only to the exact previous factory allowlist.
    # An empty rule set is unrestricted and must also remain untouched.
    cursor = await db.execute(
        "SELECT rule_type, rule_value FROM entity_visibility_rules WHERE agent_id = 'timer-agent'"
    )
    previous_defaults = {"persistent_notification", "media_player", "input_datetime", "assist_satellite"}
    rules = {(row[0], row[1]) for row in await cursor.fetchall()}
    if rules == {("domain_include", domain) for domain in previous_defaults}:
        await db.execute(
            "INSERT OR IGNORE INTO entity_visibility_rules (agent_id, rule_type, rule_value) "
            "VALUES ('timer-agent', 'domain_include', 'timer_list')"
        )
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (60)")


async def _migrate_to_61(db: aiosqlite.Connection) -> None:
    # No backfill. The recorded HA account cannot identify who spoke on a shared device.
    cursor = await db.execute("PRAGMA table_info(conversations)")
    if not any(row[1] == "history_scope" for row in await cursor.fetchall()):
        await db.execute("ALTER TABLE conversations ADD COLUMN history_scope TEXT")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (61)")


async def _migrate_to_62(db: aiosqlite.Connection) -> None:
    await db.execute(USER_PREFERENCES_DDL)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (62)")


async def _migrate_to_63(db: aiosqlite.Connection) -> None:
    await db.execute(USER_FACTS_DDL)
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (63)")


async def _migrate_to_64(db: aiosqlite.Connection) -> None:
    # Editor IDs must remain stale even after the highest ID is deleted. Keep the sequence intact on retry.
    async with db.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'user_preferences'") as cursor:
        row = await cursor.fetchone()
    if row is None:
        await db.execute(USER_PREFERENCES_DDL)
    elif "AUTOINCREMENT" not in row[0].upper():
        # SQLite does not implicitly begin a transaction for ALTER TABLE.
        await db.execute("SAVEPOINT preferences_v64")
        try:
            await db.execute("ALTER TABLE user_preferences RENAME TO user_preferences_v63")
            await db.execute(USER_PREFERENCES_DDL)
            await db.execute(
                "INSERT INTO user_preferences (id, owner, kind, room, value) "
                "SELECT id, owner, kind, room, value FROM user_preferences_v63"
            )
            await db.execute("DROP TABLE user_preferences_v63")
        except BaseException:
            await db.execute("ROLLBACK TO preferences_v64")
            raise
        finally:
            await db.execute("RELEASE preferences_v64")
    await db.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (64)")


# Ordered registry of (version, migration_callable). Each migration records
# its own version marker. Applied in ascending order for versions greater
# than the current schema version.
MIGRATIONS: list[tuple[int, Callable[[aiosqlite.Connection], Awaitable[None]]]] = [
    (2, _migrate_to_2),
    (3, _migrate_to_3),
    (4, _migrate_to_4),
    (5, _migrate_to_5),
    (6, _migrate_to_6),
    (7, _migrate_to_7),
    (8, _migrate_to_8),
    (9, _migrate_to_9),
    (10, _migrate_to_10),
    (11, _migrate_to_11),
    (12, _migrate_to_12),
    (13, _migrate_to_13),
    (14, _migrate_to_14),
    (15, _migrate_to_15),
    (16, _migrate_to_16),
    (17, _migrate_to_17),
    (18, _migrate_to_18),
    (19, _migrate_to_19),
    (20, _migrate_to_20),
    (21, _migrate_to_21),
    (22, _migrate_to_22),
    (23, _migrate_to_23),
    (24, _migrate_to_24),
    (25, _migrate_to_25),
    (26, _migrate_to_26),
    (27, _migrate_to_27),
    (28, _migrate_to_28),
    (29, _migrate_to_29),
    (30, _migrate_to_30),
    (31, _migrate_to_31),
    (32, _migrate_to_32),
    (33, _migrate_to_33),
    (34, _migrate_to_34),
    (35, _migrate_to_35),
    (36, _migrate_to_36),
    (37, _migrate_to_37),
    (38, _migrate_to_38),
    (39, _migrate_to_39),
    (40, _migrate_to_40),
    (41, _migrate_to_41),
    (42, _migrate_to_42),
    (43, _migrate_to_43),
    (44, _migrate_to_44),
    (45, _migrate_to_45),
    (46, _migrate_to_46),
    (47, _migrate_to_47),
    (48, _migrate_to_48),
    (49, _migrate_to_49),
    (50, _migrate_to_50),
    (51, _migrate_to_51),
    (52, _migrate_to_52),
    (53, _migrate_to_53),
    (54, _migrate_to_54),
    (55, _migrate_to_55),
    (56, _migrate_to_56),
    (57, _migrate_to_57),
    (58, _migrate_to_58),
    (59, _migrate_to_59),
    (60, _migrate_to_60),
    (61, _migrate_to_61),
    (62, _migrate_to_62),
    (63, _migrate_to_63),
    (64, _migrate_to_64),
]


# Highest schema version this build knows how to produce.
LATEST_SCHEMA_VERSION: int = MIGRATIONS[-1][0]

# Pre-migration snapshots live in this directory next to the DB file.
SNAPSHOT_DIR_NAME = "backups"
# Number of pre-migration snapshots kept; older ones are deleted.
SNAPSHOT_RETENTION = 3
_SNAPSHOT_NAME_RE = re.compile(r"^pre-migration-v(\d+)-to-v(\d+)-(\d{8}T\d{6}Z)(?:-(\d+))?\.db$")


class SchemaDowngradeError(RuntimeError):
    """The database was migrated by a newer HA-AgentHub version than this build."""


class MigrationBackupError(RuntimeError):
    """The pre-migration snapshot could not be written; migrations were not applied."""


def _downgrade_error(current_version: int, backup_dir: Path | None = None) -> SchemaDowngradeError:
    where = str(backup_dir) if backup_dir is not None else f"the '{SNAPSHOT_DIR_NAME}/' directory next to the DB file"
    return SchemaDowngradeError(
        f"Database schema version {current_version} is newer than the latest schema version "
        f"{LATEST_SCHEMA_VERSION} known to this HA-AgentHub build: the database was migrated by a newer "
        f"HA-AgentHub version. Refusing to start. Run the newer HA-AgentHub image again, or stop the container, "
        f"restore the matching pre-migration snapshot from {where} and start the matching older image "
        f"(see docs/backup-restore.md)."
    )


async def _read_schema_version(db: aiosqlite.Connection) -> int | None:
    """Return the recorded schema version, or ``None`` for a fresh database."""
    cursor = await db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'")
    if await cursor.fetchone() is None:
        return None
    cursor = await db.execute("SELECT MAX(version) FROM schema_version")
    row = await cursor.fetchone()
    if row is None or row[0] is None:
        return None
    return int(row[0])


def _snapshot_sort_key(path: Path) -> tuple[str, int]:
    match = _SNAPSHOT_NAME_RE.match(path.name)
    if match is None:  # pragma: no cover - callers only pass matching names
        return ("", 0)
    return (match.group(3), int(match.group(4) or 0))


def _list_snapshots(backup_dir: Path) -> list[Path]:
    """Return pre-migration snapshots in ``backup_dir``, oldest first (blocking; run in a thread)."""
    if not backup_dir.is_dir():
        return []
    snapshots = [p for p in backup_dir.iterdir() if p.is_file() and _SNAPSHOT_NAME_RE.match(p.name)]
    return sorted(snapshots, key=_snapshot_sort_key)


def _next_snapshot_path(backup_dir: Path, from_version: int, to_version: int) -> Path:
    """Pick a non-existing snapshot path (blocking; run in a thread)."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"pre-migration-v{from_version}-to-v{to_version}-{stamp}"
    candidate = backup_dir / f"{base}.db"
    counter = 1
    while candidate.exists() or candidate.with_name(candidate.name + ".partial").exists():
        candidate = backup_dir / f"{base}-{counter}.db"
        counter += 1
    return candidate


def _prune_snapshots(backup_dir: Path, keep: int) -> list[Path]:
    """Delete all but the newest ``keep`` snapshots (blocking; run in a thread)."""
    snapshots = _list_snapshots(backup_dir)
    removed: list[Path] = []
    for old in snapshots[: max(len(snapshots) - keep, 0)]:
        try:
            old.unlink()
            removed.append(old)
        except OSError:
            logger.warning("Could not delete old pre-migration snapshot %s", old, exc_info=True)
    return removed


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove partial snapshot %s", path, exc_info=True)


async def _create_pre_migration_snapshot(
    db: aiosqlite.Connection, db_path: Path, from_version: int, to_version: int
) -> Path:
    """Write a consistent ``VACUUM INTO`` copy of the database and prune old snapshots.

    ``db`` must not have an open transaction (SQLite refuses ``VACUUM`` inside
    one). The statement runs on aiosqlite's worker thread; filesystem work is
    pushed to ``asyncio.to_thread`` so the event loop never blocks.
    """
    backup_dir = db_path.parent / SNAPSHOT_DIR_NAME
    target: Path | None = None
    partial: Path | None = None
    try:
        target = await asyncio.to_thread(_next_snapshot_path, backup_dir, from_version, to_version)
        # Write to a temporary name first so a failed snapshot never matches
        # the retention pattern or looks like a usable backup.
        partial = target.with_name(target.name + ".partial")
        await db.execute("VACUUM INTO ?", (str(partial),))
        await asyncio.to_thread(partial.replace, target)
        size = (await asyncio.to_thread(target.stat)).st_size
    except Exception as exc:
        if partial is not None:
            await asyncio.to_thread(_unlink_quietly, partial)
        destination = target if target is not None else backup_dir
        logger.error(
            "Pre-migration snapshot to %s failed; aborting startup without applying migrations v%d -> v%d. "
            "Free disk space or fix permissions, or set MIGRATION_BACKUP=false to migrate without a snapshot.",
            destination,
            from_version,
            to_version,
            exc_info=True,
        )
        raise MigrationBackupError(f"Pre-migration snapshot to {destination} failed: {exc}") from exc

    logger.info(
        "Pre-migration snapshot written: %s (%d bytes, schema v%d -> v%d)", target, size, from_version, to_version
    )
    removed = await asyncio.to_thread(_prune_snapshots, backup_dir, SNAPSHOT_RETENTION)
    for old in removed:
        logger.info("Removed old pre-migration snapshot %s", old)
    return target


async def _prepare_migrations(db: aiosqlite.Connection, db_path: Path, *, backup_enabled: bool) -> Path | None:
    """Pre-flight for :func:`_run_migrations`; call outside any transaction.

    - Fresh database (no recorded schema version): nothing to do.
    - Recorded version newer than :data:`LATEST_SCHEMA_VERSION`: raise
      :class:`SchemaDowngradeError`.
    - Migrations pending and ``backup_enabled``: write a snapshot and return
      its path; raise :class:`MigrationBackupError` when that fails.
    """
    current_version = await _read_schema_version(db)
    if current_version is None:
        return None
    if current_version > LATEST_SCHEMA_VERSION:
        error = _downgrade_error(current_version, db_path.parent / SNAPSHOT_DIR_NAME)
        logger.error("%s", error)
        raise error
    if current_version >= LATEST_SCHEMA_VERSION:
        return None
    if not backup_enabled:
        logger.warning(
            "MIGRATION_BACKUP=false: applying schema migrations v%d -> v%d without a pre-migration snapshot",
            current_version,
            LATEST_SCHEMA_VERSION,
        )
        return None
    return await _create_pre_migration_snapshot(db, db_path, current_version, LATEST_SCHEMA_VERSION)


async def _run_migrations(db: aiosqlite.Connection) -> None:
    """Run incremental schema migrations based on schema_version."""
    cursor = await db.execute("SELECT MAX(version) FROM schema_version")
    row = await cursor.fetchone()
    current_version = row[0] if row and row[0] else 1
    if current_version > LATEST_SCHEMA_VERSION:
        raise _downgrade_error(current_version)

    for version, migrate in MIGRATIONS:
        if version > current_version:
            await migrate(db)
