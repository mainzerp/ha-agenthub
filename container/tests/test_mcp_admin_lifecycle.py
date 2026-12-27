"""Exercise admin routes against the real MCP registry, tool cache and temporary database."""

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.db.repository import McpServerRepository
from app.mcp.registry import MCPServerRegistry
from app.mcp.tools import MCPToolManager
from tests.conftest import build_integration_test_app

pytestmark = pytest.mark.integration
_SERVERS = "/api/admin/mcp-servers"


@pytest.fixture
async def admin(db_repository, monkeypatch):
    registry = MCPServerRegistry()
    app = build_integration_test_app(
        override_admin_session=True, mcp_registry=registry, mcp_tool_manager=MCPToolManager(registry)
    )
    monkeypatch.setattr("app.db.repository.SetupStateRepository.is_complete", AsyncMock(return_value=True))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        yield client


@pytest.mark.parametrize("connected", [True, False])
async def test_registered_tools_follow_connection_and_removal(admin, monkeypatch, connected):
    tools = [{"name": "lookup", "description": "Look up a room"}]
    transport = MagicMock(connected=connected)
    transport.connect = AsyncMock(return_value=connected)
    transport.list_tools = AsyncMock(return_value=tools)
    transport.disconnect = AsyncMock()
    monkeypatch.setattr("app.mcp.registry.MCPClient", MagicMock(return_value=transport))
    server = {"name": "rooms", "transport": "stdio", "command_or_url": "room-service", "env_vars": {"LANG": "en"}}
    created = await admin.post(_SERVERS, json=server)
    assert created.status_code == 201
    assert created.json() == {"name": "rooms", "connected": connected}
    assert transport.list_tools.await_count == int(connected)
    listing = (await admin.get(_SERVERS)).json()
    entry = next(s for s in listing if s["name"] == "rooms")
    assert entry["connected"] is connected
    assert entry["is_builtin"] is False
    assert (await McpServerRepository.get("rooms"))["env_vars"] == {"LANG": "en"}
    discovered = await admin.get(f"{_SERVERS}/rooms/tools")
    assert discovered.status_code == 200
    assert discovered.json() == (tools if connected else [])
    assert (await admin.delete(f"{_SERVERS}/rooms")).status_code == 200
    transport.disconnect.assert_awaited_once()
    assert await McpServerRepository.get("rooms") is None
    assert (await admin.get(f"{_SERVERS}/rooms/tools")).status_code == 404
    assert (await admin.delete(f"{_SERVERS}/rooms")).status_code == 404


async def test_builtin_server_is_protected_and_unknown_transport_is_rejected(admin):
    await McpServerRepository.upsert("wikipedia-search", "stdio", "wiki-service")
    listing = (await admin.get(_SERVERS)).json()
    assert next(s for s in listing if s["name"] == "wikipedia-search")["is_builtin"] is True
    assert (await admin.delete(f"{_SERVERS}/wikipedia-search")).status_code == 403
    assert await McpServerRepository.get("wikipedia-search") is not None
    invalid = {"name": "unknown", "transport": "unsupported", "command_or_url": "unused"}
    assert (await admin.post(_SERVERS, json=invalid)).status_code == 400
    assert await McpServerRepository.get("unknown") is None


async def test_tool_assignments_are_idempotent_and_isolated_per_agent(admin):
    path = f"{_SERVERS}/agent-tools"
    tool = {"server_name": "rooms", "tool_name": "lookup"}
    assert (await admin.post(f"{path}/lighting", json={"tool_name": "lookup"})).status_code == 400
    for agent in ("lighting", "climate", "lighting"):
        assert (await admin.post(f"{path}/{agent}", json=tool)).status_code == 200
    summary = (await admin.get(f"{path}-summary")).json()
    assert summary["lighting"] == summary["climate"] == [tool]
    assert (await admin.delete(f"{path}/lighting/rooms/lookup")).status_code == 200
    assert (await admin.get(f"{path}/lighting")).json() == []
    assert (await admin.get(f"{path}/climate")).json() == [tool]
    assert "lighting" not in (await admin.get(f"{path}-summary")).json()
