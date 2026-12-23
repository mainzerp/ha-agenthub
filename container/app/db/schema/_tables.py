"""Table creation DDL for the SQLite schema."""

import aiosqlite

# Recorded voice turns (opt-in ``voice.speaker_id.keep_audio``): the
# identification result, the embedding and the VAD-trimmed audio file name
# (``<data dir>/voice_turns/<audio_path>``). ``id`` is a uuid4 hex string so
# the id is known before the row is written. The ``assigned_*`` columns are
# set when the admin assigns the turn to a profile as an enrollment sample;
# the repository clears them when that profile or sample is deleted (the FKs
# are only a backstop on connections with ``PRAGMA foreign_keys=ON``). Shared
# by the fresh-install DDL and migration 53.
VOICE_TURNS_DDL = """
    CREATE TABLE IF NOT EXISTS voice_turns (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        conversation_id TEXT,
        trace_id TEXT,
        duration_s REAL,
        speech_s REAL,
        embedding BLOB NOT NULL,
        dim INTEGER NOT NULL,
        model TEXT NOT NULL,
        status TEXT NOT NULL,
        speaker_profile_id INTEGER,
        score REAL,
        margin REAL,
        audio_path TEXT NOT NULL,
        assigned_profile_id INTEGER REFERENCES voice_profiles(id) ON DELETE SET NULL,
        assigned_sample_id INTEGER REFERENCES voice_samples(id) ON DELETE SET NULL,
        assigned_at TEXT
    )
"""

VOICE_TURNS_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_created_at ON voice_turns(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_trace_id ON voice_turns(trace_id)",
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_assigned_sample ON voice_turns(assigned_sample_id)",
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_assigned_profile ON voice_turns(assigned_profile_id)",
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_speaker_profile ON voice_turns(speaker_profile_id)",
)

# Per-satellite settings: one row per Home Assistant device_id with a JSON
# profile validated by ``app.models.satellite_profile.SatelliteProfile``, so
# new profile fields need no migration. Shared by the fresh-install DDL and
# migration 59.
SATELLITE_PROFILES_DDL = """
    CREATE TABLE IF NOT EXISTS satellite_profiles (
        device_id TEXT PRIMARY KEY,
        profile TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
"""

USER_PREFERENCES_DDL = """
    CREATE TABLE IF NOT EXISTS user_preferences (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner TEXT NOT NULL CHECK (trim(owner) <> ''),
        kind TEXT NOT NULL,
        room TEXT NOT NULL,
        value TEXT NOT NULL,
        UNIQUE (owner, kind, room)
    )
"""


USER_FACTS_DDL = """
    CREATE TABLE IF NOT EXISTS user_facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scope TEXT NOT NULL CHECK (scope = 'household' OR scope GLOB 'user:?*'),
        topic_key TEXT NOT NULL,
        topic TEXT NOT NULL CHECK (length(topic) BETWEEN 1 AND 80),
        value TEXT NOT NULL CHECK (length(value) BETWEEN 1 AND 240),
        UNIQUE (scope, topic_key)
    )
"""


async def _create_tables(db: aiosqlite.Connection) -> None:
    """Create all tables if they do not exist."""

    await db.execute("""
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            value_type TEXT NOT NULL DEFAULT 'string',
            category TEXT NOT NULL DEFAULT 'general',
            description TEXT,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS agent_configs (
            agent_id TEXT PRIMARY KEY,
            enabled INTEGER NOT NULL DEFAULT 1,
            model TEXT,
            timeout INTEGER NOT NULL DEFAULT 5,
            max_iterations INTEGER NOT NULL DEFAULT 3,
            temperature REAL NOT NULL DEFAULT 0.2,
            max_tokens INTEGER NOT NULL DEFAULT 1024,
            description TEXT,
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            reasoning_effort TEXT
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS custom_agents (
            name TEXT PRIMARY KEY,
            description TEXT,
            system_prompt TEXT NOT NULL,
            model_override TEXT,
            timeout_sec INTEGER,
            mcp_tools TEXT,
            entity_visibility TEXT,
            intent_patterns TEXT,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS entity_matching_config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            description TEXT,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS aliases (
            alias TEXT PRIMARY KEY,
            entity_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    # 0.23.0: organic LLM-expansion cache. Created EMPTY: NO seed data
    # for any language. Created in _create_tables (in addition to
    # migration v18) so fresh test DBs that skip migrations still have
    # the table. Both paths use IF NOT EXISTS and are safe to re-run.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS query_synonym_cache (
            token TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT '',
            expansions TEXT NOT NULL DEFAULT '[]',
            created_at INTEGER NOT NULL,
            last_used_at INTEGER NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (token, language)
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS mcp_servers (
            name TEXT PRIMARY KEY,
            transport TEXT NOT NULL,
            command_or_url TEXT NOT NULL,
            env_vars TEXT,
            timeout INTEGER NOT NULL DEFAULT 30,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS secrets (
            key TEXT PRIMARY KEY,
            encrypted_value BLOB NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS admin_accounts (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_login TEXT
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS setup_state (
            step TEXT PRIMARY KEY,
            completed INTEGER NOT NULL DEFAULT 0,
            completed_at TEXT
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS entity_visibility_rules (
            agent_id TEXT NOT NULL,
            rule_type TEXT NOT NULL,
            rule_value TEXT NOT NULL,
            PRIMARY KEY (agent_id, rule_type, rule_value)
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS plugins (
            name TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            version TEXT,
            description TEXT,
            loaded_at TEXT
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS agent_mcp_tools (
            agent_id TEXT NOT NULL,
            server_name TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            PRIMARY KEY (agent_id, server_name, tool_name)
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            user_text TEXT NOT NULL,
            agent_id TEXT,
            response_text TEXT,
            action_executed TEXT,
            cache_hit TEXT,
            latency_ms REAL,
            user_id TEXT,
            device_id TEXT,
            history_scope TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    # Session memory: relational metadata only. The vectors live in the
    # dedicated session_memory.db sqlite-vec sidecar (app.memory.vector_store)
    # -- the main-DB layer never loads the vec extension. memory_turns
    # deliberately holds NO text columns; snippet text is fetched by joining
    # conversations on conversation_row_id. user_id NULL = anonymous bucket.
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

    await db.execute("""
        CREATE TABLE IF NOT EXISTS analytics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            agent_id TEXT,
            data TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS trace_spans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            span_name TEXT NOT NULL,
            agent_id TEXT,
            parent_span TEXT,
            start_time TEXT NOT NULL,
            end_time TEXT,
            duration_ms REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'ok',
            metadata TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS trace_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL UNIQUE,
            conversation_id TEXT,
            user_input TEXT,
            final_response TEXT,
            agents TEXT,
            total_duration_ms REAL,
            label TEXT,
            source TEXT,
            routing_agent TEXT,
            routing_confidence REAL,
            routing_duration_ms REAL,
            routing_reasoning TEXT,
            agent_instructions TEXT,
            conversation_turns TEXT,
            device_id TEXT,
            area_id TEXT,
            device_name TEXT,
            area_name TEXT,
            voice_followup INTEGER DEFAULT 0,
            verbatim_terms TEXT,
            cache_hit_type TEXT,
            user_name TEXT,
            identity_source TEXT,
            user_name_source TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS send_device_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            device_type TEXT NOT NULL CHECK(device_type IN ('notify', 'tts')),
            ha_service_target TEXT NOT NULL,
            person_entity_id TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    # 0.26.0: AgentHub-managed timer scheduler. Persists every non-native
    # timer (notification, delayed_action, sleep, snooze, internal plain)
    # so they survive container restarts. The HA timer.* helper-pool
    # concept was removed in 0.26.0; AgentHub owns timer state directly.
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
            briefing INTEGER NOT NULL DEFAULT 0,
            payload_json TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending',
            fired_at INTEGER,
            cancelled_at INTEGER
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS calendar_user_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            phonetic_key TEXT,
            calendar_entity_ids_json TEXT NOT NULL DEFAULT '[]',
            reminder_offsets_json TEXT NOT NULL DEFAULT '[1440, 60, 15]',
            is_default_user INTEGER NOT NULL DEFAULT 0,
            person_entity_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        )
    """)

    await db.execute("""
        CREATE TABLE IF NOT EXISTS calendar_entity_settings (
            entity_id TEXT PRIMARY KEY,
            friendly_name TEXT,
            enabled INTEGER NOT NULL DEFAULT 1,
            is_universal INTEGER NOT NULL DEFAULT 0,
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

    # Per-entry audit trail for cache validator runs. Created in
    # _create_tables (in addition to migration v43) so fresh test DBs
    # that skip migrations still have the table. Both paths use
    # IF NOT EXISTS and are safe to re-run.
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

    # Users seen on external chat clients (Open WebUI) and their optional
    # Home Assistant user mapping. Also created by migration v45; both
    # paths use IF NOT EXISTS and are safe to re-run.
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

    # Voice profiles for speaker identification and their enrollment
    # samples (float32 embedding bytes). Also created by migration v49
    # (``speech_s`` added by v51); both paths are safe to re-run.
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
            speech_s REAL,
            created_at TEXT NOT NULL
        )
    """)
    await db.execute(VOICE_TURNS_DDL)
    await db.execute(SATELLITE_PROFILES_DDL)
    await db.execute(USER_PREFERENCES_DDL)
    await db.execute(USER_FACTS_DDL)
