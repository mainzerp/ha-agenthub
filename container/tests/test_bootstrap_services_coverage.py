"""Verify optional service setup without running a provider or an MCP subprocess."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI

from app.bootstrap import _entity_matcher, _llm, _mcp, _memory
from app.db.repository import AgentMcpToolsRepository, McpServerRepository
from app.entity.aliases import AliasResolver
from app.mcp.registry import MCPServerRegistry
from app.mcp.tools import MCPToolManager


@pytest.fixture
def mcp_app(db_repository, monkeypatch):
    app = FastAPI()
    app.state.mcp_registry = MCPServerRegistry()
    app.state.mcp_tool_manager = MCPToolManager(app.state.mcp_registry)
    clients = {}

    def client(name, **kwargs):
        transport = Mock(connected=True)
        transport.connect = AsyncMock(return_value=True)
        transport.list_tools = AsyncMock(return_value=[{"name": "search"}, {"name": "lookup"}])
        clients[name] = transport
        return transport

    monkeypatch.setattr("app.mcp.registry.MCPClient", client)
    return app, clients


async def test_builtin_mcp_servers_are_assigned_once_and_respect_user_removals(mcp_app):
    app, clients = mcp_app
    await _mcp.setup_mcp(app, "lifespan")
    servers = {"duckduckgo-search", "wikipedia-search"}
    assert clients.keys() == servers
    tools = await AgentMcpToolsRepository.get_tools("general-agent")
    assert {(t["server_name"], t["tool_name"]) for t in tools} == {
        (server, tool) for server in servers for tool in ("search", "lookup")
    }
    await AgentMcpToolsRepository.unassign_tool("general-agent", "wikipedia-search", "lookup")
    await _mcp.setup_mcp(app, "restart")
    assert len(await AgentMcpToolsRepository.get_tools("general-agent")) == 3
    for transport in clients.values():
        transport.list_tools.assert_not_awaited()


@pytest.mark.parametrize("connected", [False, True])
async def test_both_mcp_registrations_survive_discovery_or_connection_failure(mcp_app, monkeypatch, connected):
    app, _ = mcp_app
    monkeypatch.setattr(McpServerRepository, "list_enabled", AsyncMock(side_effect=RuntimeError("Load failed")))
    client = Mock(connected=connected, connect=AsyncMock(return_value=connected))
    client.list_tools = AsyncMock(side_effect=RuntimeError("Discovery failed"))
    monkeypatch.setattr("app.mcp.registry.MCPClient", Mock(return_value=client))
    await _mcp.setup_mcp(app, "lifespan")
    assert client.connect.await_count == 2
    assert client.list_tools.await_count == (2 if connected else 0)
    assert {s["name"] for s in await McpServerRepository.list_all()} == {"duckduckgo-search", "wikipedia-search"}
    assert await AgentMcpToolsRepository.get_tools("general-agent") == []


async def test_mcp_assignment_failure_does_not_skip_other_builtin_server(mcp_app, monkeypatch):
    app, _ = mcp_app
    assign = AsyncMock(side_effect=RuntimeError("Database unavailable"))
    monkeypatch.setattr(AgentMcpToolsRepository, "assign_tool", assign)
    await _mcp.setup_mcp(app, "lifespan")
    assert {attempt.args[1] for attempt in assign.await_args_list} == {"duckduckgo-search", "wikipedia-search"}
    assert await AgentMcpToolsRepository.get_tools("general-agent") == []


async def test_bootstrap_completion_resolves_provider_options_and_reuses_client(monkeypatch):
    resolve = AsyncMock(return_value={"api_base": "https://provider.invalid/v1"})
    choice = SimpleNamespace(message=SimpleNamespace(content="  answer  "))
    complete = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
    monkeypatch.setattr("app.llm.providers.resolve_provider_params", resolve)
    monkeypatch.setattr("litellm.acompletion", complete)
    app = FastAPI()
    client = await _llm.setup_llm_client(app, "lifespan")
    assert await _llm.setup_llm_client(app, "reload") is client
    messages = [{"role": "user", "content": "question"}]
    with pytest.raises(ValueError, match="model is required"):
        await client.complete("helper", messages)
    resolve.assert_not_awaited()

    result = await client.complete("helper", messages, model="test", reasoning_effort="low")
    assert result == "answer"
    resolve.assert_awaited_once_with("test")
    complete.assert_awaited_once_with(
        messages=messages,
        model="test",
        api_base="https://provider.invalid/v1",
        reasoning_effort="low",
        drop_params=True,
        max_tokens=256,
        temperature=0.2,
        timeout=60,
    )
    choice.message = None
    assert await client.complete("helper", messages, model="test", temperature=0, timeout=5) == ""
    assert "reasoning_effort" not in complete.await_args.kwargs
    assert complete.await_args.kwargs["timeout"] == 5
    assert complete.await_args.kwargs["temperature"] == 0
    complete.return_value = SimpleNamespace(choices=[])
    with pytest.raises(RuntimeError, match="Empty choices"):
        await client.complete("helper", messages, model="test")


@pytest.mark.parametrize("enabled", [False, RuntimeError("Unavailable setting")])
async def test_memory_backfill_requires_positive_opt_in(monkeypatch, enabled):
    service = SimpleNamespace(is_enabled=AsyncMock(side_effect=[enabled]), backfill=AsyncMock())
    monkeypatch.setattr(_memory, "init_memory_service", lambda: service)
    app = FastAPI()
    await _memory.setup_memory(app)
    service.backfill.assert_not_called()
    assert not hasattr(app.state, "memory_backfill_task")


async def test_expansion_recovers_after_provider_failure_and_caches_success(db_repository, monkeypatch):
    app = FastAPI()
    ha = SimpleNamespace(get_user_language=AsyncMock(side_effect=ConnectionError("Offline")))
    complete = AsyncMock(side_effect=[RuntimeError("Provider unavailable"), '{"expansions": ["lamp"]}'])
    monkeypatch.setattr("app.llm.client.complete", complete)
    matcher = await _entity_matcher.setup_entity_matcher(app, "lifespan", ha, Mock(), AliasResolver())
    assert matcher._index_language is None
    expand = matcher._expansion_service.expand
    assert await expand("light", source_language="en", index_language=None) == []
    assert await expand("light", source_language="en", index_language=None) == ["lamp"]
    assert await expand("LIGHT", source_language="en", index_language=None) == ["lamp"]
    assert complete.await_count == 2
    assert complete.await_args.args[0] == "orchestrator"
