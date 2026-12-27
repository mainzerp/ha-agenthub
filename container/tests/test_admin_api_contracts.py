"""Admin HTTP contracts backed by the real repositories and an isolated SQLite cache."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app.a2a.registry import AgentRegistry
from app.api.routes import cache_api, dashboard_api
from app.cache.cache_manager import CacheManager
from app.cache.sqlite_cache_store import COLLECTION_ROUTING_CACHE, SqliteCacheStore
from app.db.repository import (
    AgentConfigRepository,
    AnalyticsRepository,
    CacheValidatorAuditRepository,
    CustomAgentRepository,
    ExternalUserMappingRepository,
    SettingsRepository,
    SetupStateRepository,
    TraceSpanRepository,
    TraceSummaryRepository,
)
from tests.conftest import build_integration_test_app
from tests.helpers import make_action_cache_entry


@pytest.fixture
def app(db_repository, monkeypatch):
    monkeypatch.setattr(SetupStateRepository, "is_complete", AsyncMock(return_value=True))
    return build_integration_test_app(override_admin_session=True, registry=AgentRegistry())


@pytest.fixture
async def admin(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver/api/admin/") as client:
        yield client


@pytest.fixture
def cache(app, tmp_path):
    store = SqliteCacheStore(str(tmp_path / "cache.db"))
    app.state.cache_manager = CacheManager(store)
    yield store
    store.close()


async def test_visibility_map_merges_index_counts_with_saved_rules(app, admin):
    await CustomAgentRepository.create("garden", "Read the garden sensors.")
    app.state.entity_index = Mock()
    app.state.entity_index._store.get.return_value = {
        "metadatas": [
            {"domain": "sensor", "device_class": "moisture"},
            {"domain": "sensor", "device_class": "moisture"},
            {"domain": "light"},
        ]
    }
    path = "domain-agent-map"
    response = await admin.put(path, json={"domain": "valve", "agent_ids": ["custom-garden"]})
    assert response.json() == {"domain": "valve", "agents": ["custom-garden"], "status": "ok"}
    response = await admin.put(
        path + "/device-class", json={"device_class": "moisture", "agent_ids": ["custom-garden"]}
    )
    assert response.json() == {"device_class": "moisture", "agents": ["custom-garden"], "status": "ok"}

    data = (await admin.get(path)).json()
    assert "custom-garden" in data["all_agents"]
    assert "light-agent" in data["all_agents"]
    assert "orchestrator" not in data["all_agents"]
    domains = {row["domain"]: row for row in data["domains"]}
    assert list(domains) == sorted(domains)
    assert domains["valve"] == {"domain": "valve", "entity_count": 0, "agents": ["custom-garden"]}
    assert domains["light"]["entity_count"] == 1
    assert domains["sensor"]["entity_count"] == 2
    assert "custom-garden" in domains["sensor"]["agents"]
    assert data["device_class_agents"]["moisture"] == ["custom-garden"]
    assert {"device_class": "moisture", "entity_count": 2, "agents": ["custom-garden"]} in data["device_classes"]

    await admin.put(path, json={"domain": "valve", "agent_ids": []})
    await admin.put(path + "/device-class", json={"device_class": "moisture", "agent_ids": []})
    cleared = (await admin.get(path)).json()
    assert "valve" not in {row["domain"] for row in cleared["domains"]}
    assert {"device_class": "moisture", "entity_count": 2, "agents": []} in cleared["device_classes"]


async def test_visibility_map_keeps_rules_when_index_and_custom_agents_are_unavailable(app, admin, monkeypatch):
    app.state.entity_index = Mock()
    app.state.entity_index._store.get.side_effect = RuntimeError("index offline")
    monkeypatch.setattr(CustomAgentRepository, "list_all", AsyncMock(side_effect=RuntimeError("unavailable")))
    await admin.put("domain-agent-map", json={"domain": "light", "agent_ids": ["light-agent"]})
    data = (await admin.get("domain-agent-map")).json()
    assert {"domain": "light", "entity_count": 0, "agents": ["light-agent"]} in data["domains"]
    assert "light-agent" in data["all_agents"]


async def test_cache_search_filters_before_pagination_and_orders_by_last_access(admin, cache):
    await asyncio.to_thread(
        cache.upsert,
        COLLECTION_ROUTING_CACHE,
        ids=["old", "new", "other"],
        documents=["get the light level", "switch the lamp on", "check the door"],
        metadatas=[
            {"agent_id": "sensor-agent", "last_accessed": "2026-03-01"},
            {"agent_id": "light-agent", "last_accessed": "2026-03-02"},
            {"agent_id": "lock-agent", "last_accessed": "2026-03-03"},
        ],
    )
    for page, expected_id in enumerate(["new", "old"], start=1):
        response = await admin.get("cache/entries", params={"search": "LIGHT", "per_page": 1, "page": page})
        data = response.json()
        assert data["total"] == data["pages"] == 2
        assert data["page"] == page
        assert [row["id"] for row in data["entries"]] == [expected_id]


async def test_cache_restore_scopes_replace_and_skips_action_without_provenance(admin, app, cache):
    manager = app.state.cache_manager
    action = make_action_cache_entry()
    await manager.store_action_async(action)
    await asyncio.to_thread(manager.store_routing, action.query_text, action.agent_id, 0.95)
    export = await admin.get("cache/export")
    assert export.status_code == 200
    envelope = export.json()
    assert envelope["tiers"]["routing"][0]["query_text"] == action.query_text
    original = envelope["tiers"]["action"][0]
    assert original["origin_provenance"] is True
    envelope["tiers"]["action"].append({**original, "query_text": "old command", "origin_provenance": False})

    assert (await admin.post("cache/flush", json={"tier": "invalid"})).json()["status"] == "error"
    for tier in ("action", "routing"):
        entries = (await admin.get("cache/entries", params={"tier": tier})).json()
        entry_id = entries["entries"][0]["id"]
        response = await admin.delete(f"cache/entries/{entry_id}", params={"tier": tier})
        assert response.json() == {"status": "ok", "deleted": entry_id}
        assert (await admin.get("cache/entries", params={"tier": tier})).json()["total"] == 0

    await asyncio.to_thread(manager.store_routing, "turn the fan on", "fan-agent", 0.9)
    await manager.store_action_async(make_action_cache_entry(query_text="turn the lamp on"))
    response = await admin.post(
        "cache/import",
        files={"file": ("export.json", json.dumps(envelope), "application/json")},
        data={"mode": "replace", "tiers": " action "},
    )
    summary = response.json()
    assert summary["status"] == "ok" and summary["mode"] == "replace"
    assert set(summary["tiers"]) == {"action"}
    restored = summary["tiers"]["action"]
    assert restored["imported"] == restored["skipped"] == 1
    assert "provenance" in restored["warnings"][0]
    stats = (await admin.get("cache/stats")).json()
    assert stats["action"]["count"] == stats["routing"]["count"] == 1
    after = (await admin.get("cache/export")).json()["tiers"]
    assert after["action"][0]["query_text"] == action.query_text
    assert after["routing"][0]["query_text"] == "turn the fan on"


async def test_bad_cache_uploads_are_rejected_before_replace(admin, app, cache, monkeypatch):
    await app.state.cache_manager.store_action_async(make_action_cache_entry())
    upload = {"file": ("cache.json", b"malformed", "application/json")}
    for fields, detail in [
        ({"mode": "invalid"}, "Invalid mode"),
        ({"tiers": "unsupported"}, "No supported tiers"),
        ({"mode": "replace"}, "invalid JSON"),
    ]:
        response = await admin.post("cache/import", files=upload, data=fields)
        assert response.status_code == 400
        assert detail in response.json()["detail"]
    monkeypatch.setattr(cache_api, "MAX_IMPORT_BYTES", 8)
    response = await admin.post("cache/import", files=upload, data={"mode": "replace"})
    assert response.status_code == 413
    assert (await admin.get("cache/stats")).json()["action"]["count"] == 1


async def test_cache_endpoints_before_initialization(admin):
    assert (await admin.get("cache/stats")).json()["status"] == "not_initialized"
    assert (await admin.get("cache/entries")).json() == {"entries": [], "total": 0}
    for response in (
        await admin.delete("cache/entries/missing"),
        await admin.post("cache/flush", json={}),
        await admin.post("cache/validate"),
        await admin.get("cache/validate/history"),
    ):
        assert response.json()["status"] == "error"
        assert "not initialized" in response.json()["detail"]
    assert (await admin.get("cache/export")).status_code == 503
    assert (await admin.post("cache/import", files={"file": ("data.json", b"{}")})).status_code == 503


async def test_cache_failures_hide_storage_details_and_keep_previous_runs_available(admin, app, cache, monkeypatch):
    monkeypatch.setattr(cache, "count", Mock(side_effect=OSError("internal storage path")))
    monkeypatch.setattr(
        CacheValidatorAuditRepository, "list_for_run", AsyncMock(side_effect=OSError("internal storage path"))
    )
    app.state.cache_validator = AsyncMock()
    app.state.cache_validator.run_once.side_effect = OSError("internal storage path")
    app.state.cache_validator.get_history.return_value = [{"id": 7, "scanned": 4}]
    for response in (
        await admin.get("cache/stats"),
        await admin.get("cache/entries"),
        await admin.post("cache/flush", json={}),
        await admin.post("cache/validate"),
        await admin.get("cache/validate/history/7/entries"),
    ):
        assert response.json()["status"] == "error"
        assert "internal storage path" not in response.text
    history = await admin.get("cache/validate/history")
    assert history.json() == {"status": "ok", "history": [{"id": 7, "scanned": 4}]}


async def test_cache_transfer_handles_missing_model_and_failed_storage_write(admin, app, cache, monkeypatch):
    await app.state.cache_manager.store_action_async(make_action_cache_entry())
    with monkeypatch.context() as patch:
        patch.setattr(SettingsRepository, "get_value", AsyncMock(side_effect=OSError("settings unavailable")))
        export = await admin.get("cache/export?tier=action")
    assert export.json()["embedding_model"] == "unknown"
    assert len(export.json()["tiers"]["action"]) == 1
    monkeypatch.setattr(cache, "upsert", Mock(side_effect=OSError("private storage path")))
    response = await admin.post("cache/import", files={"file": ("cache.json", export.content)})
    assert response.status_code == 500
    assert response.json()["detail"] == "Cache import failed"
    assert (await admin.get("cache/stats")).json()["action"]["count"] == 1


async def _trace_detail(admin, spans, *, user_input, final_response, **summary):
    """Persist a trace without a duration so the viewer must recover it from the spans."""
    await TraceSummaryRepository.create(
        {"trace_id": "turn", "user_input": user_input, "final_response": final_response, **summary}
    )
    await TraceSpanRepository.insert_batch(
        [
            {
                "trace_id": "turn",
                "start_time": f"2026-03-01T10:00:00.{index * 50:03d}+00:00",
                "duration_ms": 25,
                "span_name": name,
                "agent_id": agent,
                "metadata": metadata,
            }
            for index, (name, agent, metadata) in enumerate(spans)
        ]
    )
    response = await admin.get("traces/turn")
    assert response.status_code == 200
    return response.json()


async def test_sequential_trace_pairs_tools_and_fallback_responses_with_their_own_agent(admin):
    query = "Send the forecast to Sam"
    trace = await _trace_detail(
        admin,
        [
            ("classify", "orchestrator", {"target_agent": "weather-agent", "condensed_task": query}),
            ("dispatch_content", "weather-agent", {"content_agent": "weather-agent"}),
            ("filler_generate", "filler-agent", {"filler_text": "Checking", "was_sent": True}),
            ("filler_send", "orchestrator", {"filler_text": "Checking"}),
            ("mcp_tool_call", "weather-agent", {"tool_name": "forecast", "arguments": {"days": 1}, "result": "Rain"}),
            ("dispatch", "weather-agent", {"agent_response": "Rain today", "ttft_ms": 0, "tps": 12, "latency_ms": 75}),
            ("dispatch_send", "send-agent", {"send_target": "Sam"}),
            ("mcp_tool_call", "send-agent", {"tool_name": "notify", "argument_keys": ["recipient"]}),
            ("dispatch", "send-agent", {"agent_response": "Sent"}),
            ("return", "orchestrator", {"mediated": True}),
        ],
        user_input=query,
        final_response="I sent the forecast.",
    )
    assert trace["duration_ms"] == 475
    execution = next(row for row in trace["agent_executions"] if row["response"] == "Rain today")
    assert (execution["ttft_ms"], execution["tps"], execution["latency_ms"]) == (0, 12, 75)
    user, content, forecast, generated, sent, delivery, notify, answer = trace["agent_communication"]
    assert user["task"] == query
    assert content["sequential_step"] == "content" and content["task_pass_through"]
    assert content["response"] == "Rain today"
    assert (forecast["from_agent"], forecast["to_agent"]) == ("weather-agent", "tool: forecast")
    assert json.loads(forecast["task"]) == {"days": 1}
    assert generated["filler_stage"] == "generated" and generated["filler_was_sent"]
    assert sent["filler_stage"] == "sent" and sent["response"] == "Checking"
    assert (delivery["sequential_step"], delivery["task"], delivery["response"]) == ("send", "Sam", "Sent")
    assert notify["from_agent"] == "send-agent" and notify["task"] == ["recipient"]
    assert answer["response"] == trace["final_response"] and not answer["response_unchanged"]


@pytest.mark.parametrize("sent", [False, True])
async def test_single_agent_trace_distinguishes_generated_and_sent_filler(admin, sent):
    query = "What is the temperature?"
    filler = {"filler_text": "Checking", "was_sent": sent}
    spans = [
        ("classify", "orchestrator", {"target_agent": "sensor-agent", "condensed_task": query}),
        ("filler_generate", "filler-agent", filler),
    ]
    if sent:
        spans.append(("filler_send", "orchestrator", filler))
    spans.append(("dispatch", "sensor-agent", {"agent_response": "23 degrees"}))
    trace = await _trace_detail(admin, spans, user_input=query, final_response="23 degrees")
    steps = trace["agent_communication"]
    assert steps[1]["task_pass_through"] and steps[1]["to_agent"] == "sensor-agent"
    assert steps[2]["filler_was_sent"] is sent
    assert [s["filler_stage"] for s in steps if s.get("is_filler")] == (
        ["generated", "sent"] if sent else ["generated"]
    )
    assert steps[-2]["from_agent"] == "sensor-agent"
    assert steps[-2]["response"] == steps[-1]["response"] == "23 degrees"
    assert steps[-1]["response_unchanged"]


async def test_parallel_trace_preserves_separate_tasks_and_merged_reply(admin):
    tasks = {"light-agent": "Switch on the lamp", "fan-agent": "Start the fan"}
    agents = ", ".join(tasks)
    trace = await _trace_detail(
        admin,
        [
            ("classify", "orchestrator", {"multi_agent": True, "target_agent": agents}),
            ("dispatch", "light-agent", {"condensed_task": tasks["light-agent"], "agent_response": "Lamp on"}),
            ("dispatch", "fan-agent", {"condensed_task": tasks["fan-agent"], "agent_response": "Fan on"}),
            ("return", "orchestrator", {"mediated": True}),
        ],
        user_input="Turn on the lamp and fan",
        final_response="Both on",
        agent_instructions=tasks,
    )
    assert trace["routing"]["multi_agent"]
    assert trace["routing"]["all_agents"] == agents
    assert trace["routing"]["agent_instructions"] == tasks
    steps = trace["agent_communication"]
    assert {s["to_agent"]: s["task"] for s in steps if s.get("parallel")} == tasks
    assert steps[-1]["from_agent"] == agents
    assert steps[-1]["response"] == "Both on" and not steps[-1]["response_unchanged"]


async def test_cached_trace_distinguishes_execution_from_rewrite_failure(admin):
    trace = await _trace_detail(
        admin,
        [
            (
                "ha_action",
                "light-agent",
                {"entity": "light.desk", "cached": True, "success": True, "action": "turn_on"},
            ),
            ("rewrite", "rewrite-agent", {"success": False, "original_text": "Lamp on"}),
            ("return", "orchestrator", {"response_cache_hit": True}),
        ],
        user_input="Turn on the lamp",
        final_response="Lamp on",
    )
    assert trace["routing"]["action_cache_hit"]
    assert trace["action_targets"] == [{"entity_id": "light.desk", "action": "turn_on", "success": True}]
    _, action, rewrite, final = trace["agent_communication"]
    assert (action["to_agent"], action["response"]) == ("light.desk", "success")
    assert rewrite["rewrite_failed"] and rewrite["task"] == "Lamp on"
    assert final["action_cache_hit"] and final["response"] == "Lamp on"


async def test_trace_csv_filters_by_label_and_counts_conversation_turns(admin):
    query = "Yes, please.\nSend it now."
    await TraceSummaryRepository.create(
        {"trace_id": "one", "user_input": query, "conversation_turns": [{"role": "user"}, {"role": "assistant"}]}
    )
    await TraceSummaryRepository.create({"trace_id": "two", "user_input": "Other"})
    assert (await admin.put("traces/one/label", json={"label": "review"})).status_code == 200
    export = await admin.get("traces/export", params={"label": "review"})
    rows = list(csv.DictReader(io.StringIO(export.text)))
    assert [row["Trace ID"] for row in rows] == ["one"]
    assert rows[0]["User Input"] == query
    assert rows[0]["Conversation Turns"] == "2"


async def test_trace_with_invalid_timestamp_still_shows_diagnostics(admin):
    await TraceSummaryRepository.create({"trace_id": "incomplete"})
    await TraceSpanRepository.insert(
        "incomplete", "memory_retrieval", "invalid", 5, "orchestrator", metadata={"cancelled": True}
    )
    trace = (await admin.get("traces/incomplete")).json()
    assert trace["duration_ms"] is None
    assert "cancelled" in trace["agent_executions"][0]["response"]


async def test_overview_aggregates_per_request_rates_latency_and_warnings(admin, app, cache):
    app.state.entity_index = Mock()
    app.state.entity_index.get_stats.return_value = {"count": 17}
    app.state.mcp_registry.list_servers.return_value = ["weather"]
    await AnalyticsRepository.insert("request", "light-agent", {"latency_ms": 100})
    await AnalyticsRepository.insert("request", "light-agent", {"latency_ms": 300})
    await AnalyticsRepository.insert("request", "fan-agent", {"latency_ms": 50})
    await AnalyticsRepository.insert("request")
    for event in ("action_hit", "semantic_hit", "miss", "miss", "both_miss", "agent_timeout"):
        await AnalyticsRepository.insert(event)
    await AnalyticsRepository.insert("rewrite_invocation", data={"success": False})
    await AnalyticsRepository.insert("rewrite_invocation", data={"success": True})
    await TraceSummaryRepository.create({"trace_id": "recent", "user_input": "x" * 140})

    compact = (await admin.get("overview")).json()
    extended = (await admin.get("overview/extended")).json()
    for overview in (compact, extended):
        assert overview["entity_count"] == 17 and overview["mcp_server_count"] == 1
        assert overview["time_range_hours"] == 24
        assert overview["recent_requests"] == 4 and overview["cache_hit_rate"] == 50
    assert extended["avg_latency_ms"] == 150
    assert (extended["latency_p50"], extended["latency_p95"], extended["latency_p99"]) == (100, 300, 300)
    assert extended["agent_distribution"] == [
        {"agent_id": "fan-agent", "request_count": 1, "avg_latency_ms": 50},
        {"agent_id": "light-agent", "request_count": 2, "avg_latency_ms": 200},
        {"agent_id": "unknown", "request_count": 1, "avg_latency_ms": 0},
    ]
    assert extended["cache_tier"] == {"routing_hits": 1, "action_hits": 1, "misses": 2}
    assert extended["warnings"] == {"agent_timeouts": 1, "rewrite_failures": 1}
    assert sum(extended["request_trend"]["data"]) == 4
    assert extended["recent_traces"][0]["user_input"] == "x" * 120


async def test_health_reports_index_progress_and_queue_pressure(admin, app, cache):
    app.state.entity_index = Mock()
    app.state.entity_index.get_stats.return_value = {
        "embedding_status": {"state": "syncing", "processed": 3, "total": 12, "progress": 25}
    }
    app.state.task_queue = Mock(_max_workers=4)
    app.state.task_queue.qsize.return_value = 100
    app.state.startup_time = time.time() - 3661
    health = (await admin.get("health/extended")).json()
    assert health["entity_index"] == {"status": "warning", "detail": "syncing (3/12)", "progress": 25}
    assert health["task_queue"] == {"status": "warning", "pending_count": 100, "max_workers": 4}
    assert health["uptime"]["seconds"] >= 3661
    assert health["cache"]["status"] == "healthy" and health["ha_connection"]["status"] == "healthy"

    app.state.entity_index.get_stats.return_value = {"embedding_status": {"state": "error"}}
    app.state.task_queue.qsize.return_value = 99
    health = (await admin.get("health/extended")).json()
    assert health["entity_index"] == {"status": "error", "detail": "Index build failed"}
    assert health["task_queue"]["status"] == "healthy"

    app.state.entity_index.get_stats.return_value = {"count": 12}
    health = (await admin.get("health/extended")).json()
    assert health["entity_index"] == {"status": "healthy", "count": 12}


async def test_health_and_overview_degrade_independently_when_services_fail(admin, app, monkeypatch):
    failure = OSError("private connection details")
    app.state.ha_client.get_states.side_effect = failure
    app.state.mcp_registry.list_servers.side_effect = failure
    app.state.entity_index = Mock()
    app.state.entity_index.get_stats.side_effect = failure
    app.state.task_queue = Mock()
    app.state.task_queue.qsize.side_effect = failure
    app.state.cache_manager = AsyncMock()
    app.state.cache_manager.get_stats_async.side_effect = failure
    monkeypatch.setattr(AnalyticsRepository, "query_by_range", AsyncMock(side_effect=failure))
    monkeypatch.setattr(TraceSummaryRepository, "list_filtered", AsyncMock(side_effect=failure))

    response = await admin.get("health/extended")
    assert "private connection details" not in response.text
    components = response.json()
    for key in ("ha_connection", "cache", "entity_index", "mcp_servers"):
        assert components[key]["status"] == "error"
    assert components["task_queue"]["status"] == "unknown"
    for path in ("overview", "overview/extended"):
        overview = (await admin.get(path)).json()
        assert overview["entity_count"] == overview["mcp_server_count"] == 0
        assert overview["recent_requests"] == overview["cache_hit_rate"] == 0
        if path == "overview/extended":
            assert overview["recent_traces"] == []


async def test_agent_toggle_updates_registry_and_saved_configuration(admin, app):
    path = "agents/send-agent"
    for enabled in (True, True, False):
        response = await admin.put(path, json={"enabled": enabled})
        assert response.json() == {"status": "ok", "agent_id": "send-agent"}
        card = await app.state.registry.discover("send-agent")
        assert (card is not None) is enabled
        assert bool((await admin.get(path)).json()["enabled"]) is enabled


async def test_agent_reasoning_override_can_be_cleared_and_failed_rewrite_edit_preserves_config(admin, monkeypatch):
    path = "agents/rewrite-agent"
    assert (await admin.put(path, json={"reasoning_effort": "low"})).status_code == 200
    assert (await admin.get(path)).json()["reasoning_effort"] == "low"
    assert (await admin.put(path, json={"reasoning_effort": ""})).status_code == 200
    assert (await admin.get(path)).json()["reasoning_effort"] is None

    before = (await admin.get("rewrite/config")).json()
    monkeypatch.setattr(AgentConfigRepository, "upsert", AsyncMock(side_effect=OSError("storage failure")))
    response = await admin.put("rewrite/config", json={"model": "unavailable"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to update agent"
    assert (await admin.get("rewrite/config")).json() == before


async def test_prompt_edits_round_trip_in_an_isolated_directory(admin, tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_api, "PROMPTS_DIR", tmp_path / "prompts")
    path = "agents/light-agent/prompt"
    content = "Use the user's wording.\nKeep the reply short."
    assert (await admin.get(path)).status_code == 404
    saved = await admin.put(path, json={"content": content})
    assert saved.json() == {"status": "ok", "agent_id": "light-agent", "filename": "light.txt"}
    assert (await admin.get(path)).json()["content"] == content
    invalid = "agents/bad.name/prompt"
    assert (await admin.get(invalid)).status_code == 400
    assert (await admin.put(invalid, json={"content": "other"})).status_code == 400
    assert (await admin.get(path)).json()["content"] == content
    # A file in place of the prompt directory reliably fails on Windows and POSIX.
    monkeypatch.setattr(dashboard_api, "PROMPTS_DIR", tmp_path / "prompts" / "light.txt")
    failed = await admin.put(path, json={"content": "other"})
    assert failed.status_code == 500
    assert failed.json()["detail"] == "Failed to update prompt"


async def test_unavailable_runtime_components_are_reported_before_dispatch(admin, app, monkeypatch):
    app.state.ha_client = app.state.mcp_registry = None
    monkeypatch.setattr(dashboard_api, "_dispatcher", None)
    components = (await admin.get("health/extended")).json()
    for key in ("ha_connection", "cache", "entity_index", "mcp_servers"):
        assert components[key] == {"status": "error", "detail": "Not initialized"}
    for path in ("chat", "chat/stream"):
        response = await admin.post(path, json={"text": "Lights on"})
        assert response.status_code == 503
        assert response.json()["detail"] == "Dispatcher not ready"


async def test_send_device_edits_validate_type_and_preserve_existing_mapping_on_failure(admin):
    mapping = {"display_name": "Office", "device_type": "notify", "ha_service_target": "mobile_app"}
    for key in ("display_name", "ha_service_target"):
        assert (await admin.post("send-devices", json={**mapping, key: " "})).status_code == 400
    response = await admin.post("send-devices", json=mapping)
    path = f"send-devices/{response.json()['id']}"
    assert (await admin.put(path, json={**mapping, "device_type": "invalid"})).status_code == 400
    assert (await admin.get("send-devices")).json()[0]["device_type"] == "notify"
    replacement = {**mapping, "device_type": "tts", "ha_service_target": "media_player.office"}
    assert (await admin.put(path, json=replacement)).json() == {"ok": True}
    assert (await admin.get("send-devices")).json()[0]["ha_service_target"] == "media_player.office"
    assert (await admin.delete(path)).json() == {"ok": True}
    assert (await admin.delete(path)).status_code == 404
    assert (await admin.put(path, json=replacement)).status_code == 404


async def test_send_targets_filter_ha_services_and_states(admin, app):
    app.state.ha_client.get_services.return_value = {"notify": {"phone": {}}, "light": {"turn_on": {}}}
    app.state.ha_client.get_states.return_value = [
        {"entity_id": "light.bedroom"},
        {"entity_id": "media_player.office", "attributes": {"friendly_name": "Office"}},
        {"entity_id": "media_player.garage"},
    ]
    path = "send-devices/available-targets"
    assert (await admin.get(path)).json() == [{"id": "phone", "label": "notify.phone"}]
    assert (await admin.get(path + "?type=tts")).json() == [
        {"id": "media_player.office", "label": "Office (media_player.office)"},
        {"id": "media_player.garage", "label": "media_player.garage (media_player.garage)"},
    ]
    app.state.ha_client.get_services.side_effect = ConnectionError
    app.state.ha_client.get_states.side_effect = ConnectionError
    assert (await admin.get(path)).json() == []
    assert (await admin.get(path + "?type=tts")).json() == []


async def test_external_user_mapping_survives_ha_outage_and_can_be_cleared_offline(admin, app):
    await ExternalUserMappingRepository.touch("openwebui", "id/123")
    path = "external-users/openwebui/id/123"
    app.state.ha_client.get_states.return_value = [{"entity_id": "person.sam", "attributes": {"user_id": "sam"}}]
    assert (await admin.put(path, json={"ha_user_id": "sam"})).json()["ok"]
    app.state.ha_client.get_states.side_effect = ConnectionError
    assert (await admin.put(path, json={"ha_user_id": "another"})).status_code == 502
    app.state.ha_client = None
    assert (await admin.put(path, json={"ha_user_id": "another"})).status_code == 503
    assert (await admin.get("external-users")).json()[0]["ha_user_id"] == "sam"
    assert (await admin.put(path, json={"ha_user_id": None})).json() == {"ok": True, "ha_user_id": None}
    assert (await admin.get("send-devices/available-targets")).json() == []
