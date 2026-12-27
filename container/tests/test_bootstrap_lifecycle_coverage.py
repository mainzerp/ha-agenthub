"""Verify service wiring on both setup paths and the order of graceful shutdown."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from fastapi import FastAPI

from app.bootstrap import _shutdown, _startup
from app.db.repository import SettingsRepository
from app.plugins.hooks import LifecyclePhase
from app.plugins.loader import PluginLoader


@pytest.fixture
def startup(monkeypatch, db_repository):
    """Keep the real app state, dispatchers and settings, isolate global and external effects."""
    for name in (
        "_configure_logging",
        "reset_active_ws_connections",
        "reset_active_voice_connections",
        "start_log_buffer_guard",
    ):
        monkeypatch.setattr(_startup, name, Mock())
    for name in (
        "conversation_routes",
        "ai_task_routes",
        "openai_compat_routes",
        "dashboard_api_routes",
        "admin_routes",
    ):
        monkeypatch.setattr(_startup, name, Mock())
    monkeypatch.setattr(_startup, "registry", Mock(_get_handler_for_transport=AsyncMock(return_value=None)))
    monkeypatch.setattr(_startup, "init_db", AsyncMock())
    monkeypatch.setattr(_startup, "start_log_persistence", AsyncMock())
    monkeypatch.setattr(_startup, "settings", SimpleNamespace(cookie_secure=False))
    monkeypatch.setattr("app.security.encryption.is_fernet_key_present", lambda: True)
    monkeypatch.setattr("app.security.encryption.get_fernet", Mock())
    monkeypatch.setattr(PluginLoader, "discover_and_load", AsyncMock())
    monkeypatch.setattr(_startup, "install_all_agents", AsyncMock())
    monkeypatch.setattr(_startup, "CustomAgentLoader", Mock(return_value=Mock(load_all=AsyncMock())))
    init = AsyncMock()
    tickers = Mock()
    monkeypatch.setattr("app.runtime_setup._initialize_setup_dependent_services", init)
    monkeypatch.setattr("app.api.routes.sse.register_sse_tickers", tickers)
    return SimpleNamespace(app=FastAPI(), init=init, tickers=tickers)


async def test_setup_wizard_has_dispatchers_without_ha_and_seeds_default_profile(startup, monkeypatch):
    monkeypatch.setattr(_startup.SetupStateRepository, "is_complete", AsyncMock(return_value=False))
    await SettingsRepository.delete("notification.profile")
    app = startup.app
    await _startup.setup_application(app)

    state = app.state
    startup.init.assert_not_awaited()
    assert not state.setup_runtime_initialized
    assert state.ha_client is state.entity_index is state.timer_scheduler is None
    _startup.install_all_agents.assert_awaited_once_with(app)
    _startup.CustomAgentLoader.assert_called_once_with(
        state.registry, ha_client=None, entity_index=None, mcp_tool_manager=state.mcp_tool_manager
    )
    state.custom_loader.load_all.assert_awaited_once()
    for routes in (_startup.conversation_routes, _startup.ai_task_routes, _startup.openai_compat_routes):
        routes.set_dispatcher.assert_called_once_with(state.dispatcher)
    _startup.dashboard_api_routes.set_chat_dispatcher.assert_called_once_with(state.dispatcher)
    _startup.admin_routes.set_registry.assert_called_once_with(state.registry)
    profile = json.loads(await SettingsRepository.get_value("notification.profile"))
    assert profile["tts_enabled"] and profile["voice_followup_enabled"]
    assert not profile["push_enabled"] and profile["push_targets"] == []
    startup.tickers.assert_called_once_with(app)


async def test_configured_startup_keeps_services_and_profile_despite_failing_plugins(startup, monkeypatch, caplog):
    monkeypatch.setattr(_startup.SetupStateRepository, "is_complete", AsyncMock(return_value=True))
    app = startup.app
    orchestrator = Mock()
    _startup.registry._get_handler_for_transport.return_value = orchestrator
    client, strategy = object(), object()
    phases = []

    async def initialize(app, *, source):
        assert not app.state.setup_runtime_initialized
        app.state.ha_client = client

    async def lifecycle(loader, phase):
        phases.append(phase)
        if phase == LifecyclePhase.CONFIGURE:
            loader._context.set_pipeline_strategy("dispatch", strategy)
        raise RuntimeError("Plugin failure")

    startup.init.side_effect = initialize
    monkeypatch.setattr(PluginLoader, "run_lifecycle", lifecycle)
    profile = json.dumps({"tts_enabled": False})
    await SettingsRepository.set("notification.profile", profile)
    await _startup.setup_application(app)
    startup.init.assert_awaited_once_with(app, source="lifespan")
    _startup.install_all_agents.assert_not_awaited()
    assert app.state.setup_runtime_initialized and app.state.ha_client is client
    assert await SettingsRepository.get_value("notification.profile") == profile
    assert phases == [LifecyclePhase.CONFIGURE, LifecyclePhase.STARTUP, LifecyclePhase.READY]
    assert orchestrator._event_bus is app.state.plugin_loader.event_bus
    orchestrator.apply_pipeline_strategies.assert_called_once_with({"dispatch": strategy})
    _startup.start_log_buffer_guard.assert_called_once_with(app)
    startup.tickers.assert_called_once_with(app)
    assert "COOKIE_SECURE is disabled" in caplog.text


async def test_failed_service_initialization_does_not_publish_readiness(startup, monkeypatch):
    monkeypatch.setattr(_startup.SetupStateRepository, "is_complete", AsyncMock(return_value=True))
    startup.init.side_effect = RuntimeError("HA unavailable")
    with pytest.raises(RuntimeError, match="HA unavailable"):
        await _startup.setup_application(startup.app)
    assert not startup.app.state.setup_runtime_initialized
    startup.tickers.assert_not_called()
    PluginLoader.discover_and_load.assert_not_awaited()


async def test_shutdown_drains_tasks_before_closing_stores_even_if_cleanup_fails(monkeypatch):
    app = FastAPI()
    state = app.state
    calls = Mock()
    for name in ("lifecycle", "alarm", "scheduler", "ws", "mcp", "directory", "ha", "db", "logs"):
        calls.attach_mock(AsyncMock(), name)
    state.plugin_loader = SimpleNamespace(run_lifecycle=calls.lifecycle)
    state.alarm_monitor = SimpleNamespace(stop=calls.alarm)
    state.timer_scheduler = SimpleNamespace(stop=calls.scheduler)
    state.ws_client = SimpleNamespace(disconnect=calls.ws)
    state.ha_client = SimpleNamespace(close=calls.ha)
    state.mcp_tool_manager = SimpleNamespace(invalidate_all=calls.invalidate)
    state.mcp_registry = SimpleNamespace(disconnect_all=calls.mcp)
    state.cache_manager = SimpleNamespace(flush_pending=calls.flush)
    state.cache_store = SimpleNamespace(close=calls.store)
    monkeypatch.setattr("app.ha_client.persons.get_person_directory", lambda: SimpleNamespace(aclose=calls.directory))
    monkeypatch.setattr("app.cache.vector_store.close_vector_store", calls.vectors)
    monkeypatch.setattr("app.db.schema.close_db", calls.db)
    monkeypatch.setattr("app.bootstrap._logging.stop_log_persistence", calls.logs)
    for step in (calls.lifecycle, calls.scheduler, calls.flush, calls.directory, calls.store):
        step.side_effect = RuntimeError("Cleanup error")

    async def wait_for_shutdown():
        try:
            await asyncio.Event().wait()
        finally:
            calls.drained()

    names = ("purge_task", "flush_task", "ws_task", "sync_task", "entity_index_init_task", "cache_validator_task")
    for name in names:
        setattr(state, name, asyncio.create_task(wait_for_shutdown()))
    state._background_tasks = [*(getattr(state, name) for name in names), asyncio.create_task(wait_for_shutdown())]
    state.sse_ticker_tasks = [asyncio.create_task(wait_for_shutdown())]
    await asyncio.sleep(0)
    await _shutdown.teardown(app)
    tasks = state._background_tasks + state.sse_ticker_tasks
    assert all(task.cancelled() for task in tasks)
    assert calls.mock_calls == [
        call.lifecycle(LifecyclePhase.SHUTDOWN),
        call.alarm(),
        call.scheduler(),
        call.ws(),
        *[call.drained() for _ in tasks],
        call.flush(),
        call.invalidate(),
        call.mcp(),
        call.directory(),
        call.ha(),
        call.vectors(),
        call.store(),
        call.db(),
        call.logs(),
    ]
