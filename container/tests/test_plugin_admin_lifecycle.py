"""Exercise plugin administration with temporary drop-ins and the SQLite repository."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.api.routes import plugins_api
from app.db.repository import PluginRepository
from app.plugins.hooks import LifecyclePhase
from app.plugins.loader import PluginLoader

_PLUGIN = """
from app.plugins.base import BasePlugin

class DemoPlugin(BasePlugin):
    name = "demo"
    version = "1.0"
    description = "Demo plugin"

    async def configure(self, ctx):
        self.events = ctx.events
        self.events.append("configure")

    async def startup(self, ctx):
        self.events.append("startup")

    async def ready(self, ctx):
        self.events.append("ready")

    async def shutdown(self):
        self.events.append("shutdown")
"""


@pytest.fixture
def request_stub(tmp_path, db_repository):
    ctx = SimpleNamespace(events=[])
    loader = PluginLoader(str(tmp_path), ctx)
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(plugin_loader=loader)), events=ctx.events)


async def test_discovery_uses_declared_name_and_enables_only_once(request_stub, tmp_path):
    path = tmp_path / "custom.py"
    path.write_text(_PLUGIN, encoding="utf-8")
    await PluginRepository.upsert("demo", str(path), enabled=0)
    loader = request_stub.app.state.plugin_loader
    await loader.discover_and_load()
    (row,) = await plugins_api.list_plugins(request_stub)
    assert row["name"] == "demo" and row["enabled"] == 0 and not row["loaded"]

    results = await asyncio.gather(*(plugins_api.enable_plugin(request_stub, "demo") for _ in range(2)))
    assert results == [{"name": "demo", "enabled": True}] * 2
    assert await loader.enable_plugin("demo")
    assert request_stub.events == ["configure", "startup", "ready"]
    (row,) = await plugins_api.list_plugins(request_stub)
    assert row["loaded"] and row["enabled"] and row["version"] == "1.0"
    assert await plugins_api.disable_plugin(request_stub, "demo") == {"name": "demo", "enabled": False}
    assert request_stub.events[-1] == "shutdown"
    (row,) = await plugins_api.list_plugins(request_stub)
    assert not row["loaded"] and not row["enabled"]


async def test_failed_registration_does_not_leave_a_plugin_loaded_and_can_retry(request_stub, tmp_path, monkeypatch):
    path = tmp_path / "demo.py"
    path.write_text(_PLUGIN, encoding="utf-8")
    await PluginRepository.upsert("demo", str(path), enabled=0)
    loader = request_stub.app.state.plugin_loader
    with monkeypatch.context() as m:
        m.setattr(PluginRepository, "upsert", AsyncMock(side_effect=OSError("write failed")))
        with pytest.raises(HTTPException) as error:
            await plugins_api.enable_plugin(request_stub, "demo")
        assert error.value.status_code == 400
    assert loader.loaded_plugins == {}
    assert request_stub.events == []
    assert await loader.enable_plugin("demo")
    assert request_stub.events == ["configure", "startup", "ready"]
    await loader.disable_plugin("demo")
    assert (await PluginRepository.get("demo"))["file_path"] == str(path)
    assert await loader.enable_plugin("demo")
    assert request_stub.events.count("startup") == 2


@pytest.mark.parametrize("source", ["value = 1", "raise RuntimeError('broken')", ""])
async def test_unavailable_plugins_stay_disabled(request_stub, tmp_path, source):
    path = tmp_path / "demo.py"
    if source:
        path.write_text(source, encoding="utf-8")
    await PluginRepository.upsert("demo", str(path), enabled=0)
    with pytest.raises(HTTPException) as error:
        await plugins_api.enable_plugin(request_stub, "demo")
    assert error.value.status_code == 400
    assert request_stub.app.state.plugin_loader.loaded_plugins == {}
    assert not (await PluginRepository.get("demo"))["enabled"]


async def test_lifecycle_errors_are_isolated_and_shutdown_failure_still_disables(request_stub, tmp_path, caplog):
    path = tmp_path / "demo.py"
    source = (
        _PLUGIN.replace('self.events.append("startup")', "raise TimeoutError")
        .replace('self.events.append("ready")', 'raise RuntimeError("ready failed")')
        .replace('self.events.append("shutdown")', 'raise RuntimeError("shutdown failed")')
    )
    path.write_text(source, encoding="utf-8")
    await PluginRepository.upsert("demo", str(path), enabled=0)
    loader = request_stub.app.state.plugin_loader
    assert await loader.enable_plugin("demo")
    assert "timed out" in caplog.text and "ready failed" in caplog.text
    caplog.clear()
    await loader.run_lifecycle(LifecyclePhase.STARTUP)
    await loader.run_lifecycle(LifecyclePhase.READY)
    assert "timed out" in caplog.text and "ready failed" in caplog.text
    assert await loader.disable_plugin("demo")
    assert "shutdown failed" in caplog.text
    assert not loader.loaded_plugins
    assert not (await PluginRepository.get("demo"))["enabled"]


async def test_disabled_plugin_is_not_imported_during_discovery(request_stub, tmp_path, monkeypatch):
    path = tmp_path / "demo.py"
    path.write_text(_PLUGIN, encoding="utf-8")
    await PluginRepository.upsert("demo", str(path), enabled=0)
    loader = request_stub.app.state.plugin_loader
    with monkeypatch.context() as m:
        importer = AsyncMock()
        m.setattr(loader, "_import_plugin_class", importer)
        await loader.discover_and_load()
        importer.assert_not_awaited()
    assert loader.loaded_plugins == {}
    assert await loader.enable_plugin("demo")
    assert request_stub.events == ["configure", "startup", "ready"]


@pytest.mark.parametrize("handler", [plugins_api.enable_plugin, plugins_api.disable_plugin])
async def test_uninitialized_plugin_system_returns_service_unavailable(handler, request_stub):
    request_stub.app.state.plugin_loader = None
    with pytest.raises(HTTPException) as error:
        await handler(request_stub, "demo")
    assert error.value.status_code == 503
