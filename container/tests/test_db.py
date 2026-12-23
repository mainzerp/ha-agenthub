"""Tests for app.db -- schema creation, seed data, and repository CRUD."""

from __future__ import annotations

import json
import time

import aiosqlite
import pytest

from app.db.repository import (
    AdminAccountRepository,
    AgentConfigRepository,
    AliasRepository,
    CacheValidatorAuditRepository,
    CacheValidatorRepository,
    ConversationRepository,
    CustomAgentRepository,
    EntityVisibilityRepository,
    McpServerRepository,
    MemoryRepository,
    ScheduledTimersRepository,
    SecretsRepository,
    SendDeviceMappingRepository,
    SettingsRepository,
    SetupStateRepository,
    TraceSummaryRepository,
)

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Schema creation
# ---------------------------------------------------------------------------


class TestSchemaCreation:
    async def test_all_expected_tables_exist(self, db_repository):
        expected_tables = {
            "schema_version",
            "settings",
            "agent_configs",
            "custom_agents",
            "entity_matching_config",
            "aliases",
            "mcp_servers",
            "secrets",
            "admin_accounts",
            "setup_state",
            "entity_visibility_rules",
            "plugins",
            "conversations",
            "analytics",
            "trace_spans",
            "trace_summary",
            "send_device_mappings",
            "satellite_profiles",
            "user_preferences",
            "user_facts",
        }
        async with aiosqlite.connect(str(db_repository)) as db:
            cursor = await db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            rows = await cursor.fetchall()
            actual_tables = {row[0] for row in rows}
        assert expected_tables.issubset(actual_tables), f"Missing: {expected_tables - actual_tables}"

    async def test_indexes_created(self, db_repository):
        async with aiosqlite.connect(str(db_repository)) as db:
            cursor = await db.execute("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'")
            rows = await cursor.fetchall()
            index_names = {row[0] for row in rows}
        assert "idx_settings_category" in index_names
        assert "idx_aliases_entity_id" in index_names

    async def test_schema_version_seeded(self, db_repository):
        async with aiosqlite.connect(str(db_repository)) as db:
            cursor = await db.execute("SELECT version FROM schema_version")
            row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 1


class TestScheduledTimersRepository:
    async def test_insert_persists_briefing_flag(self, db_repository):
        now = int(time.time())
        await ScheduledTimersRepository.insert(
            id="sched-briefing",
            logical_name="wake alarm",
            kind="alarm",
            created_at=now,
            fires_at=now + 120,
            duration_seconds=120,
            origin_device_id=None,
            origin_area="bedroom",
            payload_json=json.dumps({"alarm_label": "Wake Alarm"}),
            briefing=True,
        )

        row = await ScheduledTimersRepository.get("sched-briefing")
        assert row is not None
        assert row["briefing"] == 1

    async def test_update_scheduled_timer_renames(self, db_repository):
        now = int(time.time())
        await ScheduledTimersRepository.insert(
            id="sched-upd-rename",
            logical_name="old-name",
            kind="plain",
            created_at=now,
            fires_at=now + 120,
            duration_seconds=120,
            origin_device_id=None,
            origin_area=None,
            payload_json=json.dumps({}),
        )

        updated = await ScheduledTimersRepository.update_scheduled_timer(
            "sched-upd-rename",
            logical_name="new-name",
        )
        assert updated is True

        row = await ScheduledTimersRepository.get("sched-upd-rename")
        assert row is not None
        assert row["logical_name"] == "new-name"

    async def test_update_scheduled_timer_reschedules(self, db_repository):
        now = int(time.time())
        original_fires_at = now + 60
        new_fires_at = now + 3600
        await ScheduledTimersRepository.insert(
            id="sched-upd-fire",
            logical_name="resched-me",
            kind="plain",
            created_at=now,
            fires_at=original_fires_at,
            duration_seconds=60,
            origin_device_id=None,
            origin_area=None,
            payload_json=json.dumps({}),
        )

        updated = await ScheduledTimersRepository.update_scheduled_timer(
            "sched-upd-fire",
            fires_at=new_fires_at,
        )
        assert updated is True

        row = await ScheduledTimersRepository.get("sched-upd-fire")
        assert row is not None
        assert int(row["fires_at"]) == new_fires_at

    async def test_update_scheduled_timer_no_op_on_cancelled(self, db_repository):
        now = int(time.time())
        await ScheduledTimersRepository.insert(
            id="sched-upd-cancelled",
            logical_name="original",
            kind="plain",
            created_at=now,
            fires_at=now + 600,
            duration_seconds=600,
            origin_device_id=None,
            origin_area=None,
            payload_json=json.dumps({}),
        )
        await ScheduledTimersRepository.mark_cancelled("sched-upd-cancelled", now)

        updated = await ScheduledTimersRepository.update_scheduled_timer(
            "sched-upd-cancelled",
            logical_name="should-not-change",
        )
        assert updated is False

        row = await ScheduledTimersRepository.get("sched-upd-cancelled")
        assert row is not None
        assert row["logical_name"] == "original"
        assert row["state"] == "cancelled"

    async def test_update_scheduled_timer_empty_fields_returns_false(self, db_repository):
        now = int(time.time())
        await ScheduledTimersRepository.insert(
            id="sched-upd-empty",
            logical_name="keep-me",
            kind="plain",
            created_at=now,
            fires_at=now + 300,
            duration_seconds=300,
            origin_device_id=None,
            origin_area=None,
            payload_json=json.dumps({}),
        )

        updated = await ScheduledTimersRepository.update_scheduled_timer("sched-upd-empty")
        assert updated is False

        row = await ScheduledTimersRepository.get("sched-upd-empty")
        assert row is not None
        assert row["logical_name"] == "keep-me"


# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------


class TestSeedData:
    async def test_default_settings_populated(self, db_repository):
        all_settings = await SettingsRepository.get_all()
        keys = {s["key"] for s in all_settings}
        assert "cache.routing.semantic_threshold" in keys
        assert "embedding.provider" in keys
        assert "a2a.default_timeout" in keys

    async def test_current_runtime_defaults_seeded(self, db_repository):
        assert await SettingsRepository.get_value("embedding.local_model") == "intfloat/multilingual-e5-base"
        assert await SettingsRepository.get_value("embedding.dimension") == "768"
        assert await SettingsRepository.get_value("entity_matching.confidence_threshold") == "0.60"
        assert await SettingsRepository.get_value("general.conversation_context_turns") == "3"

    async def test_default_agent_configs_populated(self, db_repository):
        agents = await AgentConfigRepository.list_all()
        agent_ids = {a["agent_id"] for a in agents}
        assert "orchestrator" in agent_ids
        assert "light-agent" in agent_ids
        assert "general-agent" in agent_ids

    async def test_default_entity_matching_weights(self, db_repository):
        async with aiosqlite.connect(str(db_repository)) as db:
            cursor = await db.execute("SELECT key, value FROM entity_matching_config")
            rows = await cursor.fetchall()
        weights = {row[0]: row[1] for row in rows}
        assert "weight.levenshtein" in weights
        # The embedding signal was removed in ENTITY_RESOLUTION_REWORK.
        assert "weight.embedding" not in weights

    async def test_setup_steps_seeded(self, db_repository):
        steps = await SetupStateRepository.get_all_steps()
        step_names = {s["step"] for s in steps}
        assert "admin_password" in step_names
        assert "review_complete" in step_names
        assert len(steps) == 5

    async def test_default_visibility_rules_seeded(self, db_repository):
        rules = await EntityVisibilityRepository.get_rules("light-agent")
        rule_map = {r["rule_value"]: r["rule_type"] for r in rules}
        assert rule_map.get("light") == "domain_include"
        assert rule_map.get("switch") == "domain_include"

        rules = await EntityVisibilityRepository.get_rules("music-agent")
        rule_map = {r["rule_value"]: r["rule_type"] for r in rules}
        assert rule_map.get("media_player") == "domain_include"


# ---------------------------------------------------------------------------
# Repository CRUD -- settings
# ---------------------------------------------------------------------------


class TestSettingsRepository:
    async def test_get_existing_setting(self, db_repository):
        result = await SettingsRepository.get("cache.routing.semantic_threshold")
        assert result is not None
        assert result["value"] == "0.92"

    async def test_get_value_existing(self, db_repository):
        val = await SettingsRepository.get_value("cache.routing.semantic_threshold")
        assert val == "0.92"

    async def test_get_value_missing_returns_default(self, db_repository):
        val = await SettingsRepository.get_value("nonexistent.key", "fallback")
        assert val == "fallback"

    async def test_get_missing_key_returns_none(self, db_repository):
        result = await SettingsRepository.get("does.not.exist")
        assert result is None

    async def test_set_new_setting(self, db_repository):
        await SettingsRepository.set("test.key", "test_value", category="test")
        val = await SettingsRepository.get_value("test.key")
        assert val == "test_value"

    async def test_set_overwrites_existing(self, db_repository):
        await SettingsRepository.set("cache.routing.semantic_threshold", "0.85")
        val = await SettingsRepository.get_value("cache.routing.semantic_threshold")
        assert val == "0.85"

    async def test_get_by_category(self, db_repository):
        results = await SettingsRepository.get_by_category("cache")
        assert len(results) > 0
        assert all(r["key"].startswith("cache.") for r in results)

    async def test_get_all_returns_many(self, db_repository):
        results = await SettingsRepository.get_all()
        assert len(results) > 10

    async def test_set_preserves_value_type_on_conflict(self, db_repository):
        """ON CONFLICT update should preserve existing value_type."""
        before = await SettingsRepository.get("cache.routing.semantic_threshold")
        assert before is not None
        assert before["value_type"] == "float"

        await SettingsRepository.set("cache.routing.semantic_threshold", "0.80")
        after = await SettingsRepository.get("cache.routing.semantic_threshold")
        assert after["value"] == "0.80"
        assert after["value_type"] == "float"

    async def test_set_preserves_category_on_conflict(self, db_repository):
        """ON CONFLICT update should preserve existing category."""
        before = await SettingsRepository.get("cache.routing.semantic_threshold")
        assert before["category"] == "cache"

        await SettingsRepository.set("cache.routing.semantic_threshold", "0.75")
        after = await SettingsRepository.get("cache.routing.semantic_threshold")
        assert after["category"] == "cache"


# ---------------------------------------------------------------------------
# Repository CRUD -- agent_configs
# ---------------------------------------------------------------------------


class TestAgentConfigRepository:
    async def test_get_existing(self, db_repository):
        cfg = await AgentConfigRepository.get("light-agent")
        assert cfg is not None
        assert cfg["agent_id"] == "light-agent"
        assert cfg["enabled"] == 1

    async def test_get_missing_returns_none(self, db_repository):
        cfg = await AgentConfigRepository.get("nonexistent-agent")
        assert cfg is None

    async def test_list_all(self, db_repository):
        agents = await AgentConfigRepository.list_all()
        assert len(agents) >= 11

    async def test_list_enabled(self, db_repository):
        enabled = await AgentConfigRepository.list_enabled()
        for agent in enabled:
            assert agent["enabled"] == 1

    async def test_upsert_update_existing(self, db_repository):
        await AgentConfigRepository.upsert("light-agent", enabled=0)
        cfg = await AgentConfigRepository.get("light-agent")
        assert cfg["enabled"] == 0

    async def test_upsert_create_new(self, db_repository):
        await AgentConfigRepository.upsert("new-test-agent", enabled=1, description="Test")
        cfg = await AgentConfigRepository.get("new-test-agent")
        assert cfg is not None
        assert cfg["description"] == "Test"


# ---------------------------------------------------------------------------
# Repository CRUD -- custom_agents
# ---------------------------------------------------------------------------


class TestCustomAgentRepository:
    async def test_create_and_get(self, db_repository):
        await CustomAgentRepository.create(
            "test-custom",
            system_prompt="You are a test agent",
            description="Test custom agent",
            mcp_tools=["tool1", "tool2"],
            intent_patterns=["pattern_a"],
        )
        agent = await CustomAgentRepository.get("test-custom")
        assert agent is not None
        assert agent["system_prompt"] == "You are a test agent"
        assert agent["mcp_tools"] == ["tool1", "tool2"]
        assert agent["intent_patterns"] == ["pattern_a"]

    async def test_list_all(self, db_repository):
        await CustomAgentRepository.create("ca-1", system_prompt="p1")
        await CustomAgentRepository.create("ca-2", system_prompt="p2")
        agents = await CustomAgentRepository.list_all()
        names = {a["name"] for a in agents}
        assert "ca-1" in names
        assert "ca-2" in names

    async def test_list_enabled(self, db_repository):
        await CustomAgentRepository.create("ca-en", system_prompt="p", enabled=1)
        await CustomAgentRepository.create("ca-dis", system_prompt="p", enabled=0)
        enabled = await CustomAgentRepository.list_enabled()
        names = {a["name"] for a in enabled}
        assert "ca-en" in names
        assert "ca-dis" not in names

    async def test_update(self, db_repository):
        await CustomAgentRepository.create("ca-upd", system_prompt="old")
        await CustomAgentRepository.update("ca-upd", system_prompt="new", description="updated")
        agent = await CustomAgentRepository.get("ca-upd")
        assert agent["system_prompt"] == "new"
        assert agent["description"] == "updated"

    async def test_delete(self, db_repository):
        await CustomAgentRepository.create("ca-del", system_prompt="temp")
        await CustomAgentRepository.delete("ca-del")
        agent = await CustomAgentRepository.get("ca-del")
        assert agent is None

    async def test_json_fields_serialize_correctly(self, db_repository):
        await CustomAgentRepository.create(
            "ca-json",
            system_prompt="p",
            entity_visibility={"domains": ["light"]},
        )
        agent = await CustomAgentRepository.get("ca-json")
        assert isinstance(agent["entity_visibility"], dict)
        assert agent["entity_visibility"]["domains"] == ["light"]


# ---------------------------------------------------------------------------
# Repository CRUD -- aliases
# ---------------------------------------------------------------------------


class TestAliasRepository:
    async def test_set_and_get(self, db_repository):
        await AliasRepository.set("nightstand lamp", "light.bedroom_nightstand")
        result = await AliasRepository.get("nightstand lamp")
        assert result == "light.bedroom_nightstand"

    async def test_get_missing_returns_none(self, db_repository):
        result = await AliasRepository.get("nonexistent_alias")
        assert result is None

    async def test_delete(self, db_repository):
        await AliasRepository.set("temp_alias", "light.temp")
        await AliasRepository.delete("temp_alias")
        result = await AliasRepository.get("temp_alias")
        assert result is None

    async def test_list_all(self, db_repository):
        await AliasRepository.set("alias_a", "light.a")
        await AliasRepository.set("alias_b", "light.b")
        all_aliases = await AliasRepository.list_all()
        alias_keys = {a["alias"] for a in all_aliases}
        assert "alias_a" in alias_keys
        assert "alias_b" in alias_keys

    async def test_upsert_overwrite(self, db_repository):
        await AliasRepository.set("dup", "light.old")
        await AliasRepository.set("dup", "light.new")
        result = await AliasRepository.get("dup")
        assert result == "light.new"


# ---------------------------------------------------------------------------
# Repository CRUD -- mcp_servers
# ---------------------------------------------------------------------------


class TestMcpServerRepository:
    async def test_create_and_get(self, db_repository):
        await McpServerRepository.create("test-mcp", "stdio", "python mcp_server.py")
        server = await McpServerRepository.get("test-mcp")
        assert server is not None
        assert server["transport"] == "stdio"

    async def test_create_with_env_vars(self, db_repository):
        await McpServerRepository.create(
            "mcp-env",
            "http",
            "http://localhost:8000",
            env_vars={"API_KEY": "secret123"},
        )
        server = await McpServerRepository.get("mcp-env")
        assert server["env_vars"] == {"API_KEY": "secret123"}

    async def test_delete(self, db_repository):
        await McpServerRepository.create("mcp-del", "stdio", "cmd")
        await McpServerRepository.delete("mcp-del")
        server = await McpServerRepository.get("mcp-del")
        assert server is None

    async def test_list_all(self, db_repository):
        await McpServerRepository.create("mcp-a", "stdio", "a")
        await McpServerRepository.create("mcp-b", "http", "b")
        servers = await McpServerRepository.list_all()
        names = {s["name"] for s in servers}
        assert "mcp-a" in names
        assert "mcp-b" in names

    async def test_list_enabled(self, db_repository):
        await McpServerRepository.create("mcp-on", "stdio", "cmd")
        servers = await McpServerRepository.list_enabled()
        names = {s["name"] for s in servers}
        assert "mcp-on" in names

    async def test_upsert_roundtrips_env_vars_as_dict(self, db_repository):
        """Q-7 regression: ``upsert`` serializes env_vars to JSON on write
        and ``get`` deserializes it back to a ``dict``."""
        env = {"API_KEY": "secret123", "REGION": "eu-west-1"}
        await McpServerRepository.upsert(
            "mcp-upsert",
            "http",
            "http://localhost:8000",
            env_vars=env,
            timeout=45,
        )
        server = await McpServerRepository.get("mcp-upsert")
        assert server is not None
        assert isinstance(server["env_vars"], dict)
        assert server["env_vars"] == env
        assert server["timeout"] == 45

        # Second upsert updates the row and round-trips the new env dict.
        new_env = {"API_KEY": "rotated"}
        await McpServerRepository.upsert(
            "mcp-upsert",
            "http",
            "http://localhost:8000",
            env_vars=new_env,
            timeout=60,
        )
        server = await McpServerRepository.get("mcp-upsert")
        assert isinstance(server["env_vars"], dict)
        assert server["env_vars"] == new_env
        assert server["timeout"] == 60


# ---------------------------------------------------------------------------
# Repository CRUD -- secrets
# ---------------------------------------------------------------------------


class TestSecretsRepository:
    async def test_store_and_retrieve(self, db_repository):
        encrypted = b"encrypted_secret_data"
        await SecretsRepository.set("ha_token", encrypted)
        result = await SecretsRepository.get("ha_token")
        assert result == encrypted

    async def test_stored_value_is_bytes(self, db_repository):
        await SecretsRepository.set("test_secret", b"\x00\x01\x02")
        result = await SecretsRepository.get("test_secret")
        assert isinstance(result, bytes)

    async def test_get_missing_returns_none(self, db_repository):
        result = await SecretsRepository.get("not_a_key")
        assert result is None


# ---------------------------------------------------------------------------
# Repository CRUD -- trace_summary
# ---------------------------------------------------------------------------


class TestTraceSummaryRepository:
    async def test_shared_search_predicates_and_pagination(self, db_repository):
        rows = [
            ("input", "needle input", "other", "light", "review", "2026-09-17 01:00:00"),
            ("conversation", "other", "needle-session", "light", "review", "2026-09-17 02:00:00"),
            ("both", "needle", "needle-session", "light", "review", "2026-09-17 03:00:00"),
            ("turn", None, "needle-session", "light", "review", "2026-09-17 04:00:00"),
            ("null", None, None, "light", "review", "2026-09-17 05:00:00"),
            ("unrelated", "other", "other", "light", "review", "2026-09-17 06:00:00"),
        ]
        for branch in ("input", "conversation"):
            for excluded, agent, label, stamp in [
                ("agent", "media", "review", "2026-09-17 12:00:00"),
                ("label", "light", "other", "2026-09-17 12:00:00"),
                ("date", "light", "review", "2026-09-18 00:00:00"),
            ]:
                rows.append(
                    (
                        f"{branch}-{excluded}",
                        "needle" if branch == "input" else "other",
                        "needle" if branch == "conversation" else "other",
                        agent,
                        label,
                        stamp,
                    )
                )
        for trace_id, text, conversation, agent, label, _stamp in rows:
            await TraceSummaryRepository.create(
                {
                    "trace_id": trace_id,
                    "user_input": text,
                    "conversation_id": conversation,
                    "routing_agent": agent,
                    "label": label,
                }
            )
        async with aiosqlite.connect(str(db_repository)) as db:
            await db.executemany(
                "UPDATE trace_summary SET created_at = ? WHERE trace_id = ?", [(row[5], row[0]) for row in rows]
            )
            await db.commit()
        filters = {
            "search": "needle",
            "agent": "light",
            "label": "review",
            "date_from": "2026-09-17",
            "date_to": "2026-09-17",
        }
        expected = ["turn", "both", "conversation", "input"]
        assert [r["trace_id"] for r in await TraceSummaryRepository.list_filtered(**filters, per_page=200)] == expected
        assert [r["trace_id"] for r in await TraceSummaryRepository.export_filtered(**filters)] == expected
        assert await TraceSummaryRepository.count_filtered(**filters) == 4
        assert [
            r["trace_id"] for r in await TraceSummaryRepository.list_filtered(**filters, per_page=2, page=2)
        ] == expected[2:]
        assert len(await TraceSummaryRepository.list_filtered(**filters, per_page=2)) == 2
        for search, count in [(None, 12), ("", 12), ("%", 11), ("NEED_E", 10), ("needle-session", 3)]:
            listed = await TraceSummaryRepository.list_filtered(search=search, per_page=200)
            exported = await TraceSummaryRepository.export_filtered(search=search)
            assert {r["trace_id"] for r in listed} == {r["trace_id"] for r in exported}
            assert len(listed) == await TraceSummaryRepository.count_filtered(search=search) == count

    @pytest.mark.parametrize(
        "day,next_day",
        [
            ("2026-09-17", "2026-09-18"),
            ("2026-01-31", "2026-02-01"),
            ("2026-12-31", "2027-01-01"),
            ("2024-02-29", "2024-03-01"),
        ],
    )
    async def test_utc_day_boundaries_and_legacy_timestamps(self, db_repository, day, next_day):
        from datetime import date, timedelta

        previous = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        stamps = [
            f"{previous} 23:59:59",
            f"{day} 00:00:00",
            f"{day} 12:00:00",
            f"{day} 23:59:59",
            f"{day} 23:59:59.999999",
            f"{day}T23:59:59.999999",
            f"{next_day} 00:00:00",
            f"{next_day}T00:00:00",
        ]
        for i in range(len(stamps)):
            await TraceSummaryRepository.create({"trace_id": str(i)})
        async with aiosqlite.connect(str(db_repository)) as db:
            await db.executemany(
                "UPDATE trace_summary SET created_at = ? WHERE trace_id = ?",
                [(stamp, str(i)) for i, stamp in enumerate(stamps)],
            )
            await db.commit()
        for filters, expected in [
            ({"date_from": day, "date_to": day}, {"1", "2", "3", "4", "5"}),
            ({"date_from": next_day, "date_to": day}, set()),
            ({"date_from": day, "date_to": f"{day} 23:59:59"}, {"1", "2", "3"}),
            ({}, {str(i) for i in range(8)}),
            ({"date_from": "", "date_to": ""}, {str(i) for i in range(8)}),
        ]:
            assert {r["trace_id"] for r in await TraceSummaryRepository.list_filtered(**filters)} == expected
            assert {r["trace_id"] for r in await TraceSummaryRepository.export_filtered(**filters)} == expected
            assert await TraceSummaryRepository.count_filtered(**filters) == len(expected)

    @pytest.mark.parametrize(
        "filters",
        [
            {"date_from": "2026-02-30"},
            {"date_to": "2026-02-30"},
            {"date_to": "9999-12-31"},
            {"date_from": "0000-01-01"},
        ],
    )
    async def test_invalid_recognized_dates(self, db_repository, filters):
        from app.db.repositories.trace import TraceDateValidationError

        for operation in (
            TraceSummaryRepository.list_filtered,
            TraceSummaryRepository.count_filtered,
            TraceSummaryRepository.export_filtered,
        ):
            with pytest.raises(TraceDateValidationError):
                await operation(**filters)

    def test_predicate_operands_and_fresh_parameters(self):
        from app.db.repositories.trace import _build_trace_predicates

        for value in [
            "2026-09-17T12:00:00+02:00",
            "2026-09-17 12:00:00",
            "2026-2-30",
            " 2026-09-17",
            "\uff12\uff10\uff12\uff16-09-17",
            "arbitrary",
        ]:
            sql, params = _build_trace_predicates(date_from=value, date_to=value)
            assert sql == "WHERE created_at >= ? AND created_at <= ?"
            assert params == [value, value]
        sql, params = _build_trace_predicates(search="needle", date_to="2026-09-17")
        assert sql == "WHERE (user_input LIKE ? OR conversation_id LIKE ? OR user_name LIKE ?) AND created_at < ?"
        assert params == ["%needle%", "%needle%", "%needle%", "2026-09-18"]
        params.append(10000)
        assert _build_trace_predicates(search="needle", date_to="2026-09-17")[1] == params[:-1]
        assert _build_trace_predicates() == ("", [])

    async def test_export_cap_and_list_limit(self, db_repository):
        from app.db.schema import get_db_write

        async with get_db_write() as db:
            await db.executemany(
                "INSERT INTO trace_summary (trace_id, user_input, created_at) VALUES (?, 'cap', ?)",
                [(f"cap-{i:05}", f"2026-09-17 00:00:00.{i:06}") for i in range(10001)],
            )
        assert await TraceSummaryRepository.count_filtered(search="cap") == 10001
        exported = await TraceSummaryRepository.export_filtered(search="cap")
        assert len(exported) == 10000
        assert exported[0]["trace_id"] == "cap-10000"
        assert exported[-1]["trace_id"] == "cap-00001"
        assert len(await TraceSummaryRepository.list_filtered(search="cap")) == 50
        assert (await TraceSummaryRepository.list_filtered(search="cap", page=2, per_page=10000))[0][
            "trace_id"
        ] == "cap-00000"

    async def test_equal_day_includes_timestamped_conversation(self, db_repository):
        await TraceSummaryRepository.create({"trace_id": "day", "conversation_id": "session-one"})
        async with aiosqlite.connect(str(db_repository)) as db:
            await db.execute("UPDATE trace_summary SET created_at = '2026-09-17 14:00:00'")
            await db.commit()
        filters = {"date_from": "2026-09-17", "date_to": "2026-09-17"}
        assert [r["trace_id"] for r in await TraceSummaryRepository.list_filtered(**filters)] == ["day"]
        filters["search"] = "session-one"
        assert await TraceSummaryRepository.count_filtered(**filters) == 1
        assert [r["trace_id"] for r in await TraceSummaryRepository.export_filtered(**filters)] == ["day"]

    async def test_create_and_get(self, db_repository):
        await TraceSummaryRepository.create(
            {
                "trace_id": "trace-001",
                "conversation_id": "conv-001",
                "user_input": "Turn on the kitchen light",
                "final_response": "Done, the kitchen light is on.",
                "agents": ["orchestrator", "light-agent"],
                "total_duration_ms": 345.6,
                "label": None,
                "source": "ha",
                "routing_agent": "light-agent",
                "routing_confidence": 0.95,
                "routing_duration_ms": 120.0,
                "routing_reasoning": None,
                "agent_instructions": {"light-agent": "Turn on the kitchen light"},
            }
        )
        result = await TraceSummaryRepository.get("trace-001")
        assert result is not None
        assert result["trace_id"] == "trace-001"
        assert result["user_input"] == "Turn on the kitchen light"
        assert result["routing_agent"] == "light-agent"
        assert result["routing_confidence"] == 0.95
        assert isinstance(result["agents"], list)
        assert "light-agent" in result["agents"]
        assert isinstance(result["agent_instructions"], dict)
        assert result["agent_instructions"]["light-agent"] == "Turn on the kitchen light"

    async def test_list_filtered(self, db_repository):
        await TraceSummaryRepository.create(
            {
                "trace_id": "trace-f1",
                "user_input": "Play some jazz music",
                "routing_agent": "music-agent",
                "agents": ["music-agent"],
                "source": "chat",
            }
        )
        await TraceSummaryRepository.create(
            {
                "trace_id": "trace-f2",
                "user_input": "Turn off the bedroom light",
                "routing_agent": "light-agent",
                "agents": ["light-agent"],
                "source": "ha",
            }
        )
        # No filter
        all_rows = await TraceSummaryRepository.list_filtered()
        assert len(all_rows) >= 2
        # Filter by agent
        agent_rows = await TraceSummaryRepository.list_filtered(agent="music-agent")
        assert all(r["routing_agent"] == "music-agent" for r in agent_rows)
        # Filter by search
        search_rows = await TraceSummaryRepository.list_filtered(search="jazz")
        assert len(search_rows) >= 1

    async def test_update_label(self, db_repository):
        await TraceSummaryRepository.create(
            {
                "trace_id": "trace-lbl",
                "user_input": "Test label",
                "routing_agent": "general-agent",
                "agents": [],
            }
        )
        await TraceSummaryRepository.update_label("trace-lbl", "important")
        result = await TraceSummaryRepository.get("trace-lbl")
        assert result["label"] == "important"

    async def test_activity_by_device_uses_window_newest_row_and_counts(self, db_repository):
        rows = [
            ("old", "dev1", 100.0, "-30 days"),
            ("first", "dev1", 200.0, "-3 days"),
            ("last", "dev1", None, "-1 hours"),
            ("other", "dev2", 50.0, "-2 days"),
            ("nodev", None, 10.0, "-1 days"),
            ("ignored", "dev3", 10.0, "-1 days"),
        ]
        for trace_id, device_id, duration, _offset in rows:
            await TraceSummaryRepository.create(
                {"trace_id": trace_id, "device_id": device_id, "total_duration_ms": duration}
            )
        async with aiosqlite.connect(str(db_repository)) as db:
            await db.executemany(
                "UPDATE trace_summary SET created_at = datetime('now', ?) WHERE trace_id = ?",
                [(row[3], row[0]) for row in rows],
            )
            await db.commit()
        result = await TraceSummaryRepository.activity_by_device(["dev1", "dev2", "dev4", ""], days=7)
        assert set(result) == {"dev1", "dev2"}
        assert result["dev1"]["turns"] == 2
        assert result["dev1"]["last_duration_ms"] is None
        assert result["dev1"]["last_at"] > result["dev2"]["last_at"]
        assert result["dev1"]["agenthub"] == {"samples": 1, "p50_ms": 200.0, "p95_ms": 200.0}
        assert result["dev2"] == {
            "last_at": result["dev2"]["last_at"],
            "last_duration_ms": 50.0,
            "turns": 1,
            "agenthub": {"samples": 1, "p50_ms": 50.0, "p95_ms": 50.0},
        }
        wide = await TraceSummaryRepository.activity_by_device(["dev1"], days=60)
        assert wide["dev1"]["turns"] == 3
        assert wide["dev1"]["agenthub"] == {"samples": 2, "p50_ms": 100.0, "p95_ms": 200.0}
        assert await TraceSummaryRepository.activity_by_device([], days=7) == {}

    async def test_activity_by_device_uses_nearest_ranks_for_finite_nonnegative_durations(self, db_repository):
        # The 10th and 19th of 20 sorted values exclude the one slow outlier.
        valid = [90000.0, *(n + 0.25 for n in range(18, 0, -1)), 0.0]
        invalid = [None, -1.0, "unknown", float("inf"), float("-inf")]
        for device, durations in (("mixed", valid + invalid), ("untimed", invalid)):
            for i, duration in enumerate(durations):
                await TraceSummaryRepository.create(
                    {"trace_id": f"{device}-{i}", "device_id": device, "total_duration_ms": duration}
                )

        result = await TraceSummaryRepository.activity_by_device(["mixed", "untimed"])

        assert result["mixed"]["turns"] == 25
        assert result["mixed"]["agenthub"] == {"samples": 20, "p50_ms": 9.25, "p95_ms": 18.25}
        assert result["untimed"]["turns"] == 5
        assert result["untimed"]["agenthub"] == {"samples": 0, "p50_ms": None, "p95_ms": None}

    async def test_list_labels(self, db_repository):
        await TraceSummaryRepository.create(
            {
                "trace_id": "trace-la",
                "user_input": "a",
                "label": "bug",
                "agents": [],
            }
        )
        await TraceSummaryRepository.create(
            {
                "trace_id": "trace-lb",
                "user_input": "b",
                "label": "slow",
                "agents": [],
            }
        )
        labels = await TraceSummaryRepository.list_labels()
        assert "bug" in labels
        assert "slow" in labels

    async def test_delete(self, db_repository):
        await SecretsRepository.set("del_key", b"data")
        await SecretsRepository.delete("del_key")
        result = await SecretsRepository.get("del_key")
        assert result is None

    async def test_list_keys(self, db_repository):
        await SecretsRepository.set("k1", b"v1")
        await SecretsRepository.set("k2", b"v2")
        keys = await SecretsRepository.list_keys()
        assert "k1" in keys
        assert "k2" in keys


# ---------------------------------------------------------------------------
# Repository CRUD -- admin_accounts
# ---------------------------------------------------------------------------


class TestAdminAccountRepository:
    async def test_create_and_get(self, db_repository):
        await AdminAccountRepository.create("admin", "$2b$12$fakebcrypthash")
        account = await AdminAccountRepository.get("admin")
        assert account is not None
        assert account["username"] == "admin"
        assert account["password_hash"] == "$2b$12$fakebcrypthash"

    async def test_get_missing_returns_none(self, db_repository):
        account = await AdminAccountRepository.get("nobody")
        assert account is None

    async def test_password_hash_stored(self, db_repository):
        await AdminAccountRepository.create("user1", "$2b$12$somehash")
        account = await AdminAccountRepository.get("user1")
        assert account["password_hash"].startswith("$2b$12$")

    async def test_update_last_login(self, db_repository):
        await AdminAccountRepository.create("loginuser", "$2b$12$hash")
        await AdminAccountRepository.update_last_login("loginuser")
        account = await AdminAccountRepository.get("loginuser")
        assert account["last_login"] is not None

    async def test_list_all(self, db_repository):
        await AdminAccountRepository.create("u1", "$2b$12$h1")
        await AdminAccountRepository.create("u2", "$2b$12$h2")
        accounts = await AdminAccountRepository.list_all()
        usernames = {a["username"] for a in accounts}
        assert "u1" in usernames
        assert "u2" in usernames

    async def test_duplicate_username_ignored_by_default(self, db_repository):
        """Default ``INSERT OR IGNORE`` keeps the original password (defense-in-depth)."""
        await AdminAccountRepository.create("dupuser", "$2b$12$h")
        await AdminAccountRepository.create("dupuser", "$2b$12$h2")
        account = await AdminAccountRepository.get("dupuser")
        assert account is not None
        assert account["password_hash"] == "$2b$12$h"

    async def test_duplicate_username_replaces_with_force(self, db_repository):
        """``force_overwrite=True`` (setup bootstrap) replaces the existing row."""
        await AdminAccountRepository.create("dupuser", "$2b$12$h")
        await AdminAccountRepository.create("dupuser", "$2b$12$h2", force_overwrite=True)
        account = await AdminAccountRepository.get("dupuser")
        assert account is not None
        assert account["password_hash"] == "$2b$12$h2"


# ---------------------------------------------------------------------------
# Repository CRUD -- setup_state
# ---------------------------------------------------------------------------


class TestSetupStateRepository:
    async def test_get_step(self, db_repository):
        step = await SetupStateRepository.get_step("admin_password")
        assert step is not None
        assert step["completed"] == 0

    async def test_set_step_completed(self, db_repository):
        await SetupStateRepository.set_step_completed("admin_password")
        step = await SetupStateRepository.get_step("admin_password")
        assert step["completed"] == 1
        assert step["completed_at"] is not None

    async def test_is_complete_initially_false(self, db_repository):
        result = await SetupStateRepository.is_complete()
        assert result is False

    async def test_is_complete_after_all_completed(self, db_repository):
        steps = await SetupStateRepository.get_all_steps()
        for s in steps:
            await SetupStateRepository.set_step_completed(s["step"])
        result = await SetupStateRepository.is_complete()
        assert result is True

    async def test_get_all_steps(self, db_repository):
        steps = await SetupStateRepository.get_all_steps()
        assert len(steps) == 5


# ---------------------------------------------------------------------------
# Schema migration v2 -- temperature defaults
# ---------------------------------------------------------------------------


class TestMigrationV2:
    async def test_migration_v2_lowers_agent_temperatures(self, db_repository):
        """Migration v2 should lower temperatures for action agents from 0.7 to 0.2/0.5."""
        from app.db.schema import _run_migrations

        # Simulate pre-migration state: set agents to old 0.7 default
        old_temp_agents = [
            "light-agent",
            "music-agent",
            "timer-agent",
            "climate-agent",
            "media-agent",
            "scene-agent",
            "automation-agent",
            "security-agent",
            "general-agent",
        ]
        for aid in old_temp_agents:
            await AgentConfigRepository.upsert(aid, temperature=0.7)

        # Remove migration v2 marker so migration runs
        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM schema_version WHERE version = 2")
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        # Verify temperatures updated
        for aid in [
            "light-agent",
            "music-agent",
            "timer-agent",
            "climate-agent",
            "media-agent",
            "scene-agent",
            "automation-agent",
            "security-agent",
        ]:
            cfg = await AgentConfigRepository.get(aid)
            assert cfg["temperature"] == 0.2, f"{aid} should be 0.2"
        general = await AgentConfigRepository.get("general-agent")
        assert general["temperature"] == 0.5
        # Unchanged agents
        orchestrator = await AgentConfigRepository.get("orchestrator")
        assert orchestrator["temperature"] == 0.3
        rewrite = await AgentConfigRepository.get("rewrite-agent")
        assert rewrite["temperature"] == 0.5

    async def test_migration_v2_skips_user_modified_temperatures(self, db_repository):
        """Migration should not overwrite user-customized temperature values."""
        from app.db.schema import _run_migrations

        # Simulate user changing light-agent temperature to 0.4
        await AgentConfigRepository.upsert("light-agent", temperature=0.4)

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            # Reset schema version to allow migration to re-run
            await db.execute("DELETE FROM schema_version WHERE version = 2")
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        light = await AgentConfigRepository.get("light-agent")
        assert light["temperature"] == 0.4  # Should NOT be overwritten


# ---------------------------------------------------------------------------
# Schema migration v4 -- entity visibility defaults and legacy migration
# ---------------------------------------------------------------------------


class TestMigrationV4:
    async def test_migration_v4_seeds_defaults_for_empty_agents(self, db_repository):
        """Migration v4 should insert domain_include defaults for agents with zero rules."""
        from app.db.repository import EntityVisibilityRepository
        from app.db.schema import _run_migrations

        # Clear all visibility rules to simulate pre-migration state
        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM entity_visibility_rules")
            await db.execute("DELETE FROM schema_version WHERE version >= 4")
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        # Verify default rules seeded for light-agent
        rules = await EntityVisibilityRepository.get_rules("light-agent")
        rule_values = {r["rule_value"] for r in rules if r["rule_type"] == "domain_include"}
        assert "light" in rule_values
        assert "switch" in rule_values

        # Verify music-agent
        rules = await EntityVisibilityRepository.get_rules("music-agent")
        rule_values = {r["rule_value"] for r in rules if r["rule_type"] == "domain_include"}
        assert "media_player" in rule_values

    async def test_migration_v4_skips_agents_with_existing_rules(self, db_repository):
        """Migration v4 should not overwrite existing user-configured rules."""
        from app.db.repository import EntityVisibilityRepository
        from app.db.schema import _run_migrations

        # Clear migration marker and set custom rules for light-agent
        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM entity_visibility_rules")
            await db.execute("DELETE FROM schema_version WHERE version >= 4")
            await db.execute(
                "INSERT INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
                ("light-agent", "domain_include", "custom_domain"),
            )
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        # light-agent should only have the user's custom rule, not defaults
        rules = await EntityVisibilityRepository.get_rules("light-agent")
        rule_values = {r["rule_value"] for r in rules}
        assert "custom_domain" in rule_values
        assert "light" not in rule_values  # default NOT inserted

    async def test_migration_v4_migrates_legacy_entity_rule_type(self, db_repository):
        """Migration v4 should convert 'entity' -> 'entity_include'."""
        from app.db.repository import EntityVisibilityRepository
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM entity_visibility_rules")
            await db.execute("DELETE FROM schema_version WHERE version >= 4")
            await db.execute(
                "INSERT INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
                ("test-agent", "entity", "light.kitchen"),
            )
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        rules = await EntityVisibilityRepository.get_rules("test-agent")
        assert len(rules) == 1
        assert rules[0]["rule_type"] == "entity_include"
        assert rules[0]["rule_value"] == "light.kitchen"

    async def test_migration_v4_migrates_legacy_domain_rule_type(self, db_repository):
        """Migration v4 should convert 'domain' -> 'domain_include'."""
        from app.db.repository import EntityVisibilityRepository
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM entity_visibility_rules")
            await db.execute("DELETE FROM schema_version WHERE version >= 4")
            await db.execute(
                "INSERT INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
                ("test-agent", "domain", "light"),
            )
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        rules = await EntityVisibilityRepository.get_rules("test-agent")
        assert len(rules) == 1
        assert rules[0]["rule_type"] == "domain_include"

    async def test_migration_v4_migrates_legacy_area_rule_type(self, db_repository):
        """Migration v4 should convert 'area' -> 'area_include'."""
        from app.db.repository import EntityVisibilityRepository
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM entity_visibility_rules")
            await db.execute("DELETE FROM schema_version WHERE version >= 4")
            await db.execute(
                "INSERT INTO entity_visibility_rules (agent_id, rule_type, rule_value) VALUES (?, ?, ?)",
                ("test-agent", "area", "kitchen"),
            )
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        rules = await EntityVisibilityRepository.get_rules("test-agent")
        assert len(rules) == 1
        assert rules[0]["rule_type"] == "area_include"


# ---------------------------------------------------------------------------
# Schema migration v5 -- rewrite-agent max_tokens bump
# ---------------------------------------------------------------------------


class TestMigrationV5:
    async def test_migration_v5_bumps_rewrite_agent_max_tokens(self, db_repository):
        """Migration v5 should increase rewrite-agent max_tokens from 128 to 512 (then migration 10 to 1024)."""
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            # Simulate pre-migration state
            await db.execute("UPDATE agent_configs SET max_tokens = 128 WHERE agent_id = 'rewrite-agent'")
            await db.execute("DELETE FROM schema_version WHERE version >= 5")
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        row = await AgentConfigRepository.get("rewrite-agent")
        assert row["max_tokens"] == 1024

    async def test_migration_v5_skips_user_modified_max_tokens(self, db_repository):
        """Migration v5 should not overwrite user-customized max_tokens."""
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("UPDATE agent_configs SET max_tokens = 1024 WHERE agent_id = 'rewrite-agent'")
            await db.execute("DELETE FROM schema_version WHERE version >= 5")
            await db.commit()
            await _run_migrations(db)
            await db.commit()

        row = await AgentConfigRepository.get("rewrite-agent")
        assert row["max_tokens"] == 1024  # preserved


# ---------------------------------------------------------------------------
# Schema migration v21 -- scheduled timer briefing column
# ---------------------------------------------------------------------------


class TestMigrationV21:
    async def test_migration_v21_adds_briefing_column_idempotently(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM schema_version WHERE version >= 21")
            await db.execute("ALTER TABLE scheduled_timers RENAME TO scheduled_timers_old")
            await db.execute(
                """
                CREATE TABLE scheduled_timers (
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
                """
            )
            await db.execute(
                """
                INSERT INTO scheduled_timers (
                    id, logical_name, kind, created_at, fires_at, duration_seconds,
                    origin_device_id, origin_area, payload_json, state, fired_at, cancelled_at
                )
                SELECT
                    id, logical_name, kind, created_at, fires_at, duration_seconds,
                    origin_device_id, origin_area, payload_json, state, fired_at, cancelled_at
                FROM scheduled_timers_old
                """
            )
            await db.execute("DROP TABLE scheduled_timers_old")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            columns = await (await db.execute("PRAGMA table_info(scheduled_timers)")).fetchall()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 21")
            ).fetchall()

        column_names = {row[1] for row in columns}
        assert "briefing" in column_names
        assert len(schema_versions) == 1


class TestMigrationV22:
    async def test_migration_v22_rewrites_legacy_http_transport_to_sse(self, db_repository):
        from app.db.schema import _run_migrations

        await McpServerRepository.create("legacy-http", "http", "http://localhost:9000/sse")

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("DELETE FROM schema_version WHERE version >= 22")
            await db.commit()

            await _run_migrations(db)
            await db.commit()

            row = await (await db.execute("SELECT transport FROM mcp_servers WHERE name = 'legacy-http'")).fetchone()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 22")
            ).fetchall()

        assert row is not None
        assert row["transport"] == "sse"
        assert len(schema_versions) == 1


# ---------------------------------------------------------------------------
# Schema migration v39 -- trace_summary cache_hit_type column
# ---------------------------------------------------------------------------


class TestMigrationV39:
    async def test_migration_v39_adds_cache_hit_type_column_idempotently(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            # Simulate a pre-v39 DB: rebuild trace_summary without cache_hit_type.
            await db.execute("ALTER TABLE trace_summary RENAME TO trace_summary_old")
            await db.execute(
                """
                CREATE TABLE trace_summary (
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
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            await db.execute(
                """
                INSERT INTO trace_summary (
                    id, trace_id, conversation_id, user_input, final_response, agents,
                    total_duration_ms, label, source, routing_agent, routing_confidence,
                    routing_duration_ms, routing_reasoning, agent_instructions,
                    conversation_turns, device_id, area_id, device_name, area_name,
                    voice_followup, verbatim_terms, created_at
                )
                SELECT
                    id, trace_id, conversation_id, user_input, final_response, agents,
                    total_duration_ms, label, source, routing_agent, routing_confidence,
                    routing_duration_ms, routing_reasoning, agent_instructions,
                    conversation_turns, device_id, area_id, device_name, area_name,
                    voice_followup, verbatim_terms, created_at
                FROM trace_summary_old
                """
            )
            await db.execute("DROP TABLE trace_summary_old")
            await db.execute("DELETE FROM schema_version WHERE version >= 39")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            columns = await (await db.execute("PRAGMA table_info(trace_summary)")).fetchall()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 39")
            ).fetchall()

        column_names = {row[1] for row in columns}
        assert "cache_hit_type" in column_names
        assert len(schema_versions) == 1


class TestMigrationV40:
    async def test_migration_v40_applies_idempotently(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            # Simulate a pre-v40 DB: no memory tables, conversations without user_id.
            await db.execute("DROP TABLE IF EXISTS memory_sessions")
            await db.execute("DROP TABLE IF EXISTS memory_turns")
            await db.execute("ALTER TABLE conversations RENAME TO conversations_old")
            await db.execute(
                """
                CREATE TABLE conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    agent_id TEXT,
                    response_text TEXT,
                    action_executed TEXT,
                    cache_hit TEXT,
                    latency_ms REAL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            await db.execute(
                """
                INSERT INTO conversations (
                    id, conversation_id, user_text, agent_id, response_text,
                    action_executed, cache_hit, latency_ms, created_at
                )
                SELECT
                    id, conversation_id, user_text, agent_id, response_text,
                    action_executed, cache_hit, latency_ms, created_at
                FROM conversations_old
                """
            )
            await db.execute("DROP TABLE conversations_old")
            await db.execute("DELETE FROM schema_version WHERE version >= 40")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            conv_columns = await (await db.execute("PRAGMA table_info(conversations)")).fetchall()
            tables = await (
                await db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'memory_%'")
            ).fetchall()
            indexes = await (
                await db.execute("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_memory_%'")
            ).fetchall()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 40")
            ).fetchall()

        assert "user_id" in {row[1] for row in conv_columns}
        assert {row[0] for row in tables} == {"memory_sessions", "memory_turns"}
        assert {row[0] for row in indexes} == {
            "idx_memory_sessions_user",
            "idx_memory_turns_session",
            "idx_memory_turns_user",
            "idx_memory_turns_convrow",
        }
        assert len(schema_versions) == 1


# ---------------------------------------------------------------------------
# Schema migration v41 -- embedding model switch to multilingual-e5-base
# ---------------------------------------------------------------------------


class TestMigrationV41:
    async def test_migration_v41_flips_old_default_model_and_dimension(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            # Simulate a pre-v41 DB still on the old e5-small default.
            await db.execute(
                "UPDATE settings SET value = 'intfloat/multilingual-e5-small' WHERE key = 'embedding.local_model'"
            )
            await db.execute("UPDATE settings SET value = '384' WHERE key = 'embedding.dimension'")
            await db.execute("DELETE FROM schema_version WHERE version >= 41")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            rows = await (
                await db.execute(
                    "SELECT key, value FROM settings WHERE key IN ('embedding.local_model', 'embedding.dimension')"
                )
            ).fetchall()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 41")
            ).fetchall()

        values = {row[0]: row[1] for row in rows}
        assert values["embedding.local_model"] == "intfloat/multilingual-e5-base"
        assert values["embedding.dimension"] == "768"
        assert len(schema_versions) == 1

    async def test_migration_v41_preserves_admin_override(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            # Admin overrode the model to another 384d model: both values
            # must survive the migration untouched.
            await db.execute(
                "UPDATE settings SET value = 'paraphrase-multilingual-MiniLM-L12-v2' WHERE key = 'embedding.local_model'"
            )
            await db.execute("UPDATE settings SET value = '384' WHERE key = 'embedding.dimension'")
            await db.execute("DELETE FROM schema_version WHERE version >= 41")
            await db.commit()

            await _run_migrations(db)
            await db.commit()

            rows = await (
                await db.execute(
                    "SELECT key, value FROM settings WHERE key IN ('embedding.local_model', 'embedding.dimension')"
                )
            ).fetchall()

        values = {row[0]: row[1] for row in rows}
        assert values["embedding.local_model"] == "paraphrase-multilingual-MiniLM-L12-v2"
        assert values["embedding.dimension"] == "384"


class TestRewriteAgentReasoningEffortDefault:
    async def test_fresh_seed_sets_none_for_rewrite_agent_only(self, db_repository):
        rewrite = await AgentConfigRepository.get("rewrite-agent")
        light = await AgentConfigRepository.get("light-agent")
        assert rewrite["reasoning_effort"] == "none"
        assert light["reasoning_effort"] is None

    @pytest.mark.parametrize("stored", [None, ""])
    async def test_migration_v44_sets_none_when_default(self, db_repository, stored):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            await db.execute(
                "UPDATE agent_configs SET reasoning_effort = ? WHERE agent_id IN ('rewrite-agent', 'light-agent')",
                (stored,),
            )
            await db.execute("DELETE FROM schema_version WHERE version >= 44")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            rows = await (
                await db.execute(
                    "SELECT agent_id, reasoning_effort FROM agent_configs "
                    "WHERE agent_id IN ('rewrite-agent', 'light-agent')"
                )
            ).fetchall()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 44")
            ).fetchall()

        values = {row[0]: row[1] for row in rows}
        assert values["rewrite-agent"] == "none"
        assert values["light-agent"] == stored
        assert len(schema_versions) == 1

    async def test_migration_v44_preserves_admin_choice(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            await db.execute("UPDATE agent_configs SET reasoning_effort = 'low' WHERE agent_id = 'rewrite-agent'")
            await db.execute("DELETE FROM schema_version WHERE version >= 44")
            await db.commit()

            await _run_migrations(db)
            await db.commit()

            row = await (
                await db.execute("SELECT reasoning_effort FROM agent_configs WHERE agent_id = 'rewrite-agent'")
            ).fetchone()

        assert row[0] == "low"

    async def test_seed_omits_dead_rewrite_settings(self, db_repository):
        async with aiosqlite.connect(str(db_repository)) as db:
            rows = await (
                await db.execute("SELECT key FROM settings WHERE key IN ('rewrite.model', 'rewrite.temperature')")
            ).fetchall()

        assert rows == []

    async def test_migration_v47_deletes_dead_rewrite_settings(self, db_repository):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            await db.executemany(
                "INSERT OR REPLACE INTO settings (key, value, value_type, category, description) VALUES (?, ?, ?, ?, ?)",
                [
                    ("rewrite.model", "groq/llama-3.1-8b-instant", "string", "rewrite", "legacy"),
                    ("rewrite.temperature", "0.8", "float", "rewrite", "legacy"),
                ],
            )
            await db.execute("DELETE FROM schema_version WHERE version >= 47")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            rows = await (
                await db.execute("SELECT key FROM settings WHERE key IN ('rewrite.model', 'rewrite.temperature')")
            ).fetchall()
            other = await (await db.execute("SELECT key FROM settings WHERE key = 'personality.prompt'")).fetchall()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 47")
            ).fetchall()

        assert rows == []
        assert len(other) == 1
        assert len(schema_versions) == 1

    async def test_seed_rewrite_agent_temperature(self, db_repository):
        async with aiosqlite.connect(str(db_repository)) as db:
            row = await (
                await db.execute("SELECT temperature FROM agent_configs WHERE agent_id = 'rewrite-agent'")
            ).fetchone()

        assert row[0] == 0.5

    @pytest.mark.parametrize(("before", "after"), [(0.8, 0.5), (0.3, 0.3)])
    async def test_migration_v48_lowers_default_rewrite_temperature(self, db_repository, before, after):
        from app.db.schema import _run_migrations

        async with aiosqlite.connect(str(db_repository)) as db:
            await db.execute(
                "UPDATE agent_configs SET temperature = ? WHERE agent_id = 'rewrite-agent'",
                (before,),
            )
            await db.execute("DELETE FROM schema_version WHERE version >= 48")
            await db.commit()

            await _run_migrations(db)
            await _run_migrations(db)
            await db.commit()

            row = await (
                await db.execute("SELECT temperature FROM agent_configs WHERE agent_id = 'rewrite-agent'")
            ).fetchone()
            schema_versions = await (
                await db.execute("SELECT version FROM schema_version WHERE version = 48")
            ).fetchall()

        assert row[0] == after
        assert len(schema_versions) == 1

    async def test_seed_without_column_then_migrations_set_none(self, tmp_path):
        # Databases older than migration 11 lack the column when the seed runs;
        # the seed must not fail and the migrations must apply the default.
        from app.db.schema import _create_indexes, _create_tables, _run_migrations, _seed_defaults

        async with aiosqlite.connect(str(tmp_path / "legacy.db")) as db:
            await _create_tables(db)
            await db.execute("ALTER TABLE agent_configs DROP COLUMN reasoning_effort")
            await _create_indexes(db)
            await _seed_defaults(db)
            await _run_migrations(db)
            await db.commit()

            row = await (
                await db.execute("SELECT reasoning_effort FROM agent_configs WHERE agent_id = 'rewrite-agent'")
            ).fetchone()

        assert row[0] == "none"


class TestSessionMemoryRepositories:
    async def test_history_scopes_turns_by_device_and_preserves_admin_detail(self, db_repository):
        await ConversationRepository.insert("shared", "first", device_id="left")
        await ConversationRepository.insert("shared", "second", device_id="right")
        await ConversationRepository.insert("shared", "unscoped")
        await ConversationRepository.insert("other", "unrelated", device_id="left")

        for device_id, text in (("left", "first"), ("right", "second"), (None, "unscoped")):
            rows = await ConversationRepository.get_by_conversation_id("shared", device_id=device_id)
            assert [row["user_text"] for row in rows] == [text]
        assert await ConversationRepository.get_by_conversation_id("shared", device_id="unknown") == []
        detail = await ConversationRepository.get_by_conversation_id("shared")
        assert {row["device_id"] for row in detail} == {"left", "right", None}
        assert all(row["conversation_id"] == "shared" for row in detail)

    async def test_migration_58_preserves_unscoped_turns_and_can_run_twice(self):
        from app.db.schema._migrations import _migrate_to_58

        async with aiosqlite.connect(":memory:") as db:
            await db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
            await db.execute("CREATE TABLE conversations (conversation_id TEXT, user_text TEXT)")
            await db.execute("INSERT INTO conversations VALUES ('shared', 'legacy')")
            await _migrate_to_58(db)
            await db.execute("INSERT INTO conversations VALUES ('shared', 'new', 'satellite')")
            await _migrate_to_58(db)
            cursor = await db.execute("SELECT conversation_id, user_text, device_id FROM conversations ORDER BY rowid")
            assert await cursor.fetchall() == [("shared", "legacy", None), ("shared", "new", "satellite")]
            cursor = await db.execute("SELECT version FROM schema_version")
            assert await cursor.fetchall() == [(58,)]

    async def test_conversation_insert_round_trips_user_id(self, db_repository):
        row_id = await ConversationRepository.insert(
            conversation_id="conv-mem-1",
            user_text="hello",
            response_text="hi",
            user_id="user-1",
        )
        assert row_id > 0
        rows = await ConversationRepository.get_by_conversation_id("conv-mem-1")
        assert rows[0]["user_id"] == "user-1"

    async def test_conversation_insert_defaults_user_id_null(self, db_repository):
        await ConversationRepository.insert(conversation_id="conv-mem-anon", user_text="hello")
        rows = await ConversationRepository.get_by_conversation_id("conv-mem-anon")
        assert rows[0]["user_id"] is None

    async def test_memory_repository_round_trip(self, db_repository):
        now = int(time.time())
        row_id = await ConversationRepository.insert(
            conversation_id="conv-mem-2",
            user_text="what did we discuss",
            response_text="we discussed timers",
            user_id="user-1",
        )

        session_id = await MemoryRepository.upsert_session(
            conversation_id="conv-mem-2",
            user_id="user-1",
            summary_text="what did we discuss",
            language="en",
            source="ha",
            turn_epoch=now,
        )
        assert session_id > 0

        turn_id = await MemoryRepository.insert_turn_ref(
            session_id=session_id,
            conversation_row_id=row_id,
            user_id="user-1",
            created_at=now,
        )
        assert turn_id > 0

        # Turn starts unembedded, then gets its vector reference.
        unembedded = await MemoryRepository.list_unembedded_turns(limit=10)
        assert [t["turn_id"] for t in unembedded] == [turn_id]
        assert unembedded[0]["user_text"] == "what did we discuss"

        await MemoryRepository.set_turn_vec(turn_id, 42, "test-model", 384)
        assert await MemoryRepository.list_unembedded_turns(limit=10) == []

        turns = await MemoryRepository.get_session_turns("conv-mem-2")
        assert len(turns) == 1
        assert turns[0]["user_text"] == "what did we discuss"
        assert turns[0]["response_text"] == "we discussed timers"
        assert turns[0]["user_id"] == "user-1"

        assert await MemoryRepository.count_turns() == 1

        fetched = await MemoryRepository.get_turns_by_ids([turn_id])
        assert fetched[0]["conversation_id"] == "conv-mem-2"
        assert fetched[0]["session_id"] == session_id

    async def test_upsert_session_bumps_turn_count_and_keeps_digest(self, db_repository):
        now = int(time.time())
        first_id = await MemoryRepository.upsert_session(
            conversation_id="conv-mem-3",
            user_id=None,
            summary_text="first message",
            language="en",
            source="ha",
            turn_epoch=now,
        )
        second_id = await MemoryRepository.upsert_session(
            conversation_id="conv-mem-3",
            user_id=None,
            summary_text="second message",
            language="en",
            source="ha",
            turn_epoch=now + 60,
        )
        assert second_id == first_id

        async with aiosqlite.connect(str(db_repository)) as db:
            db.row_factory = aiosqlite.Row
            row = await (
                await db.execute("SELECT * FROM memory_sessions WHERE conversation_id = 'conv-mem-3'")
            ).fetchone()
        assert row["turn_count"] == 2
        assert row["last_turn_at"] == now + 60
        # The deterministic digest always reflects the FIRST user message.
        assert row["summary_text"] == "first message"

    async def test_reset_vec_refs_clears_all(self, db_repository):
        now = int(time.time())
        row_id = await ConversationRepository.insert(conversation_id="conv-mem-4", user_text="x")
        session_id = await MemoryRepository.upsert_session("conv-mem-4", None, "x", None, None, now)
        turn_id = await MemoryRepository.insert_turn_ref(session_id, row_id, None, now)
        await MemoryRepository.set_turn_vec(turn_id, 7, "m", 384)

        cleared = await MemoryRepository.reset_vec_refs()
        assert cleared >= 1
        assert any(t["turn_id"] == turn_id for t in await MemoryRepository.list_unembedded_turns(limit=50))


# ---------------------------------------------------------------------------
# SendDeviceMappingRepository
# ---------------------------------------------------------------------------


class TestSendDeviceMappingRepository:
    async def test_create_and_get(self, db_repository):
        row_id = await SendDeviceMappingRepository.create(
            "Laura Handy",
            "notify",
            "mobile_app_lauras_iphone",
        )
        assert row_id is not None
        mapping = await SendDeviceMappingRepository.get(row_id)
        assert mapping["display_name"] == "Laura Handy"
        assert mapping["device_type"] == "notify"
        assert mapping["ha_service_target"] == "mobile_app_lauras_iphone"

    async def test_find_by_name_case_insensitive(self, db_repository):
        await SendDeviceMappingRepository.create(
            "Laura Handy",
            "notify",
            "mobile_app_lauras_iphone",
        )
        result = await SendDeviceMappingRepository.find_by_name("laura handy")
        assert result is not None
        assert result["display_name"] == "Laura Handy"

    async def test_find_by_name_not_found(self, db_repository):
        result = await SendDeviceMappingRepository.find_by_name("nonexistent")
        assert result is None

    async def test_list_all(self, db_repository):
        await SendDeviceMappingRepository.create("Device A", "notify", "svc_a")
        await SendDeviceMappingRepository.create("Device B", "tts", "media_player.b")
        mappings = await SendDeviceMappingRepository.list_all()
        assert len(mappings) == 2

    async def test_update(self, db_repository):
        row_id = await SendDeviceMappingRepository.create("Old Name", "notify", "svc_old")
        ok = await SendDeviceMappingRepository.update(row_id, display_name="New Name")
        assert ok is True
        mapping = await SendDeviceMappingRepository.get(row_id)
        assert mapping["display_name"] == "New Name"

    async def test_delete(self, db_repository):
        row_id = await SendDeviceMappingRepository.create("To Delete", "notify", "svc_del")
        ok = await SendDeviceMappingRepository.delete(row_id)
        assert ok is True
        mapping = await SendDeviceMappingRepository.get(row_id)
        assert mapping is None

    async def test_delete_nonexistent(self, db_repository):
        ok = await SendDeviceMappingRepository.delete(9999)
        assert ok is False

    async def test_find_by_name_apostrophe_mismatch(self, db_repository):
        await SendDeviceMappingRepository.create(
            "Patric's Handy",
            "notify",
            "mobile_app_patrics_handy",
        )
        result = await SendDeviceMappingRepository.find_by_name("patrics handy")
        assert result is not None
        assert result["display_name"] == "Patric's Handy"

    async def test_find_by_name_special_chars_fallback(self, db_repository):
        await SendDeviceMappingRepository.create(
            "Laura's Tablet",
            "notify",
            "mobile_app_lauras_tablet",
        )
        result = await SendDeviceMappingRepository.find_by_name("lauras tablet")
        assert result is not None
        assert result["display_name"] == "Laura's Tablet"

    async def test_find_by_name_exact_still_works(self, db_repository):
        await SendDeviceMappingRepository.create(
            "Patric's Handy",
            "notify",
            "mobile_app_patrics_handy",
        )
        result = await SendDeviceMappingRepository.find_by_name("Patric's Handy")
        assert result is not None
        assert result["display_name"] == "Patric's Handy"

    async def test_find_in_text_matches_name_inside_text(self, db_repository):
        await SendDeviceMappingRepository.create("Patric's Handy", "notify", "mobile_app_patrics_handy")
        result = await SendDeviceMappingRepository.find_in_text("Nachricht an Patrics Handy senden")
        assert result is not None
        assert result["display_name"] == "Patric's Handy"
        # Apostrophes join tokens in both the text and the name (typographic variant too).
        result = await SendDeviceMappingRepository.find_in_text("Nachricht an Patric\u2019s Handy senden")
        assert result is not None
        assert result["display_name"] == "Patric's Handy"

    async def test_find_in_text_prefers_longest_name(self, db_repository):
        await SendDeviceMappingRepository.create("Laura", "tts", "media_player.laura")
        await SendDeviceMappingRepository.create("Laura Handy", "notify", "mobile_app_laura")
        result = await SendDeviceMappingRepository.find_in_text("send message to Laura Handy")
        assert result is not None
        assert result["display_name"] == "Laura Handy"

    async def test_find_in_text_requires_word_boundaries(self, db_repository):
        await SendDeviceMappingRepository.create("Laura", "notify", "mobile_app_laura")
        assert await SendDeviceMappingRepository.find_in_text("Nachricht an Lauras Handy senden") is None

    async def test_find_in_text_tie_is_ambiguous(self, db_repository):
        await SendDeviceMappingRepository.create("Anna", "notify", "mobile_app_anna")
        await SendDeviceMappingRepository.create("Ella", "notify", "mobile_app_ella")
        assert await SendDeviceMappingRepository.find_in_text("send message to Anna and Ella") is None

    async def test_find_in_text_separate_names_are_ambiguous(self, db_repository):
        await SendDeviceMappingRepository.create("Patric", "notify", "mobile_app_patric")
        await SendDeviceMappingRepository.create("Anna", "notify", "mobile_app_anna")
        assert await SendDeviceMappingRepository.find_in_text("send message from Patric to Anna") is None
        assert await SendDeviceMappingRepository.find_in_text("Nachricht von Patric an Anna senden") is None

    async def test_find_in_text_contained_name_repeated_outside_is_ambiguous(self, db_repository):
        await SendDeviceMappingRepository.create("Laura", "tts", "media_player.laura")
        await SendDeviceMappingRepository.create("Laura Handy", "notify", "mobile_app_laura")
        result = await SendDeviceMappingRepository.find_in_text("Nachricht an Laura Handy senden")
        assert result is not None
        assert result["display_name"] == "Laura Handy"
        assert await SendDeviceMappingRepository.find_in_text("von Laura an Laura Handy") is None

    async def test_find_in_text_same_mapping_named_twice_resolves(self, db_repository):
        await SendDeviceMappingRepository.create("Anna", "notify", "mobile_app_anna")
        result = await SendDeviceMappingRepository.find_in_text("Anna, send this to Anna")
        assert result is not None
        assert result["display_name"] == "Anna"

    async def test_find_in_text_non_ascii_name_does_not_collapse(self, db_repository):
        await SendDeviceMappingRepository.create("Мама Handy", "notify", "mobile_app_mama")
        assert await SendDeviceMappingRepository.find_in_text("Nachricht an Papas Handy senden") is None
        await SendDeviceMappingRepository.create("Papas Handy", "notify", "mobile_app_papa")
        result = await SendDeviceMappingRepository.find_in_text("Nachricht an Papas Handy senden")
        assert result is not None
        assert result["display_name"] == "Papas Handy"

    async def test_find_in_text_umlaut_name(self, db_repository):
        await SendDeviceMappingRepository.create("Küche", "tts", "media_player.kueche")
        result = await SendDeviceMappingRepository.find_in_text("an Küche senden")
        assert result is not None
        assert result["display_name"] == "Küche"

    @pytest.mark.parametrize(
        ("display_name", "text"),
        [
            ("Мама Handy", "Сообщение на Мама Handy отправить"),
            ("Μαμάς Κινητό", "στείλε μήνυμα στο ΜΑΜΑΣ κινητό"),
        ],
    )
    async def test_find_in_text_cyrillic_and_greek_names(self, db_repository, display_name, text):
        await SendDeviceMappingRepository.create(display_name, "notify", "mobile_app_x")
        result = await SendDeviceMappingRepository.find_in_text(text)
        assert result is not None
        assert result["display_name"] == display_name

    async def test_find_in_text_empty_text(self, db_repository):
        await SendDeviceMappingRepository.create("Anna", "notify", "mobile_app_anna")
        assert await SendDeviceMappingRepository.find_in_text("  ?! ") is None


# ---------------------------------------------------------------------------
# Read/Write Split
# ---------------------------------------------------------------------------


class TestReadWriteSplit:
    """Verify that read and write paths function correctly."""

    async def test_concurrent_reads_do_not_block(self, db_repository):
        """Multiple concurrent reads should complete without serialization issues."""
        import asyncio

        async def read_settings():
            return await SettingsRepository.get_all()

        # Run 5 concurrent reads
        results = await asyncio.gather(*[read_settings() for _ in range(5)])
        # All should return the same seeded data
        assert all(len(r) > 0 for r in results)
        assert all(len(r) == len(results[0]) for r in results)

    async def test_write_then_read_consistent(self, db_repository):
        """A write followed by a read should see the written data."""
        await SettingsRepository.set(
            "test.rw_split", "hello", value_type="string", category="test", description="rw split test"
        )
        result = await SettingsRepository.get_value("test.rw_split")
        assert result == "hello"


# ---------------------------------------------------------------------------
# CacheValidatorRepository insert_started/update_finished + audit trail
# ---------------------------------------------------------------------------


class TestCacheValidatorAuditRepository:
    async def test_insert_started_and_update_finished(self, db_repository):
        run_id = await CacheValidatorRepository.insert_started("2026-01-01T00:00:00+00:00")
        assert run_id > 0

        await CacheValidatorRepository.update_finished(
            run_id,
            scanned=3,
            inconsistent=1,
            corrected=1,
            deleted=0,
            errors=0,
            finished_at="2026-01-01T00:01:00+00:00",
        )

        rows = await CacheValidatorRepository.list_recent(limit=1)
        assert rows[0]["id"] == run_id
        assert rows[0]["scanned"] == 3
        assert rows[0]["inconsistent"] == 1
        assert rows[0]["corrected"] == 1
        assert rows[0]["finished_at"] == "2026-01-01T00:01:00+00:00"

    async def test_insert_entry_and_list_for_run_pagination(self, db_repository):
        run_id = await CacheValidatorRepository.insert_started("2026-01-01T00:00:00+00:00")
        for i in range(3):
            await CacheValidatorAuditRepository.insert_entry(
                run_id=run_id,
                entry_id=f"entry-{i}",
                query_text=f"query {i}",
                language="en",
                agent_id="light-agent",
                service="light/turn_on",
                entity_id="light.kitchen",
                verdict="consistent",
                llm_verdict="consistent",
                old_response_text=None,
                new_response_text=None,
                old_original_response_text=None,
                new_original_response_text=None,
                deleted=False,
            )

        rows, total = await CacheValidatorAuditRepository.list_for_run(run_id, page=1, per_page=50)
        assert total == 3
        assert [r["entry_id"] for r in rows] == ["entry-0", "entry-1", "entry-2"]
        assert rows[0]["deleted"] == 0

        page1, total1 = await CacheValidatorAuditRepository.list_for_run(run_id, page=1, per_page=2)
        page2, total2 = await CacheValidatorAuditRepository.list_for_run(run_id, page=2, per_page=2)
        assert total1 == 3
        assert total2 == 3
        assert len(page1) == 2
        assert len(page2) == 1

    async def test_cleanup_old_deletes_only_expired_rows(self, db_repository):
        run_id = await CacheValidatorRepository.insert_started("2026-01-01T00:00:00+00:00")
        for entry_id in ("entry-old", "entry-new"):
            await CacheValidatorAuditRepository.insert_entry(
                run_id=run_id,
                entry_id=entry_id,
                query_text="query",
                language="en",
                agent_id="light-agent",
                service="light/turn_on",
                entity_id="light.kitchen",
                verdict="invalidate",
                llm_verdict=None,
                old_response_text="old text",
                new_response_text=None,
                old_original_response_text=None,
                new_original_response_text=None,
                deleted=True,
            )

        # Backdate one row beyond the retention window
        async with aiosqlite.connect(str(db_repository)) as db:
            await db.execute(
                "UPDATE cache_validator_audit SET created_at = datetime('now', '-120 days') "
                "WHERE entry_id = 'entry-old'"
            )
            await db.commit()

        deleted = await CacheValidatorAuditRepository.cleanup_old(90)
        assert deleted == 1

        rows, total = await CacheValidatorAuditRepository.list_for_run(run_id)
        assert total == 1
        assert rows[0]["entry_id"] == "entry-new"
        assert rows[0]["deleted"] == 1


# ---------------------------------------------------------------------------
# Satellite profiles (migration 59)
# ---------------------------------------------------------------------------


class TestSatelliteProfilesSchema:
    async def test_latest_schema_version_is_64(self):
        from app.db.schema._migrations import LATEST_SCHEMA_VERSION

        assert LATEST_SCHEMA_VERSION == 64

    async def test_migration_59_creates_table_and_can_run_twice(self):
        from app.db.schema._migrations import _migrate_to_59

        async with aiosqlite.connect(":memory:") as db:
            await db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
            await _migrate_to_59(db)
            await db.execute("INSERT INTO satellite_profiles VALUES ('dev1', '{}', '2026-12-19T10:00:00+00:00')")
            await _migrate_to_59(db)
            cursor = await db.execute("SELECT device_id FROM satellite_profiles")
            assert await cursor.fetchall() == [("dev1",)]
            cursor = await db.execute("SELECT version FROM schema_version")
            assert await cursor.fetchall() == [(59,)]

    async def test_fresh_install_and_migrations_agree(self, tmp_path):
        from app.db.schema import _create_indexes, _create_tables, _run_migrations, _seed_defaults
        from app.db.schema._migrations import LATEST_SCHEMA_VERSION
        from tests.helpers import shutdown_aiosqlite

        db = await aiosqlite.connect(str(tmp_path / "fresh.db"))
        try:
            await _create_tables(db)
            await _create_indexes(db)
            await _seed_defaults(db)
            await _run_migrations(db)
            await db.commit()
            cursor = await db.execute("SELECT MAX(version) FROM schema_version")
            assert (await cursor.fetchone())[0] == LATEST_SCHEMA_VERSION
            cursor = await db.execute("PRAGMA table_info(satellite_profiles)")
            columns = [(row[1], row[2], row[3], row[5]) for row in await cursor.fetchall()]
        finally:
            await shutdown_aiosqlite(db)
        # (name, type, notnull, pk)
        assert columns == [("device_id", "TEXT", 0, 1), ("profile", "TEXT", 1, 0), ("updated_at", "TEXT", 1, 0)]


class TestSatelliteProfileRepository:
    async def test_save_get_roundtrip_and_list_all(self, db_repository):
        from app.db.repository import SatelliteProfileRepository
        from app.models.satellite_profile import SatelliteProfile

        stored = await SatelliteProfileRepository.save("dev1", SatelliteProfile(preferred_player="media_player.den"))
        assert stored.preferred_player == "media_player.den"
        assert (await SatelliteProfileRepository.get("dev1")).preferred_player == "media_player.den"
        assert (await SatelliteProfileRepository.get("other")).preferred_player is None
        assert await SatelliteProfileRepository.list_all() == {"dev1": stored}

        async with aiosqlite.connect(str(db_repository)) as db:
            cursor = await db.execute("SELECT profile, updated_at FROM satellite_profiles WHERE device_id = 'dev1'")
            profile, updated_at = await cursor.fetchone()
        assert json.loads(profile) == {"preferred_player": "media_player.den"}
        assert updated_at

    async def test_saving_an_empty_profile_deletes_the_row(self, db_repository):
        from app.db.repository import SatelliteProfileRepository
        from app.models.satellite_profile import SatelliteProfile

        await SatelliteProfileRepository.save("dev1", SatelliteProfile(preferred_player="media_player.den"))
        await SatelliteProfileRepository.save("dev1", SatelliteProfile())
        assert await SatelliteProfileRepository.list_all() == {}
        async with aiosqlite.connect(str(db_repository)) as db:
            cursor = await db.execute("SELECT COUNT(*) FROM satellite_profiles")
            assert (await cursor.fetchone())[0] == 0

    async def test_reads_are_served_from_cache_after_first_load(self, db_repository, monkeypatch):
        from app.db.repositories import satellite_profile as module
        from app.db.repository import SatelliteProfileRepository
        from app.models.satellite_profile import SatelliteProfile

        async with aiosqlite.connect(str(db_repository)) as db:
            await db.execute(
                "INSERT INTO satellite_profiles VALUES ('dev1', '{\"preferred_player\": \"media_player.den\"}', 'x')"
            )
            await db.commit()
        assert (await SatelliteProfileRepository.get("dev1")).preferred_player == "media_player.den"

        def no_reads():
            raise AssertionError("cached reads must not touch the database")

        monkeypatch.setattr(module, "get_db_read", no_reads)
        assert (await SatelliteProfileRepository.get("dev1")).preferred_player == "media_player.den"
        await SatelliteProfileRepository.save("dev2", SatelliteProfile(preferred_player="media_player.tv"))
        assert (await SatelliteProfileRepository.get("dev2")).preferred_player == "media_player.tv"
        assert set(await SatelliteProfileRepository.list_all()) == {"dev1", "dev2"}

    async def test_invalid_rows_read_as_empty_and_warn_once(self, db_repository, caplog):
        from app.db.repository import SatelliteProfileRepository

        async with aiosqlite.connect(str(db_repository)) as db:
            await db.executemany(
                "INSERT INTO satellite_profiles VALUES (?, ?, 'x')",
                [
                    ("corrupt", "{not json"),
                    ("wrong", '{"preferred_player": "light.kitchen"}'),
                    ("newer", '{"preferred_player": "media_player.den", "future_field": 1}'),
                ],
            )
            await db.commit()
        with caplog.at_level("WARNING", logger="app.db.repositories.satellite_profile"):
            assert (await SatelliteProfileRepository.get("corrupt")).preferred_player is None
            assert (await SatelliteProfileRepository.get("wrong")).preferred_player is None
            assert (await SatelliteProfileRepository.get("corrupt")).preferred_player is None
            assert (await SatelliteProfileRepository.get("newer")).preferred_player == "media_player.den"
            profiles = await SatelliteProfileRepository.list_all()
        assert set(profiles) == {"corrupt", "wrong", "newer"}
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert sorted(r.args[0] for r in warnings) == ["corrupt", "wrong"]

    async def test_roundtrip_with_both_fields(self, db_repository):
        from app.db.repositories.satellite_profile import invalidate_satellite_profile_cache
        from app.db.repository import SatelliteProfileRepository
        from app.models.satellite_profile import SatelliteProfile

        profile = SatelliteProfile(preferred_player="media_player.den", linked_player="media_player.echo_ma")
        await SatelliteProfileRepository.save("dev1", profile)
        invalidate_satellite_profile_cache()  # force a reload from the database
        assert await SatelliteProfileRepository.get("dev1") == profile
        await SatelliteProfileRepository.save("dev1", SatelliteProfile(linked_player="media_player.echo_ma"))
        invalidate_satellite_profile_cache()
        assert await SatelliteProfileRepository.get("dev1") == SatelliteProfile(linked_player="media_player.echo_ma")


class TestSatelliteProfileModel:
    def test_fields_validate_the_media_player_pattern(self):
        from pydantic import ValidationError

        from app.models.satellite_profile import SatelliteProfile

        profile = SatelliteProfile(preferred_player="media_player.den", linked_player="media_player.echo_ma_2")
        assert profile.model_dump() == {
            "preferred_player": "media_player.den",
            "linked_player": "media_player.echo_ma_2",
        }
        for field in ("preferred_player", "linked_player"):
            for bad in ("light.den", "media_player.Den", "media_player."):
                with pytest.raises(ValidationError):
                    SatelliteProfile(**{field: bad})

    def test_unknown_stored_keys_are_ignored_and_empty_means_all_null(self):
        from app.models.satellite_profile import SatelliteProfile

        profile = SatelliteProfile.model_validate_json('{"linked_player": "media_player.x", "future": 1}')
        assert profile == SatelliteProfile(linked_player="media_player.x")
        assert not profile.is_empty()
        assert SatelliteProfile().is_empty()
