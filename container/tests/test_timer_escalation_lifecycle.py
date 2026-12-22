"""Timer escalation shares the entity observer's WebSocket and stops before it closes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI

from app.bootstrap import _entity, _shutdown

_SENSOR = "binary_sensor.kitchen_timer_ringing"


def _event(entity_id=_SENSOR, new="on"):
    return {
        "event_type": "state_changed",
        "data": {
            "entity_id": entity_id,
            "old_state": {"entity_id": entity_id, "state": "off"},
            "new_state": None if new is None else {"entity_id": entity_id, "state": new, "attributes": {}},
        },
    }


@pytest.fixture
async def observer(monkeypatch):
    app = FastAPI()
    client = Mock(hidden_entity_ids_loaded=True)
    index = Mock(initial_snapshot_loaded=False, remove_async=AsyncMock())
    ws = Mock(run=AsyncMock(), disconnect=AsyncMock())
    monitor = Mock(stop=AsyncMock())
    factory = Mock(return_value=monitor)
    monkeypatch.setattr("app.ha_client.websocket.HAWebSocketClient", Mock(return_value=ws))
    monkeypatch.setattr("app.agents.timer_escalation.TimerEscalationMonitor", factory)
    monkeypatch.setattr(_entity, "spawn_background", lambda _app, coro, _name: coro.close())
    convert = Mock()
    monkeypatch.setattr(_entity, "state_to_entity_index_entry", convert)
    await _entity.setup_entity_observers(app, "test", client, index, None)
    await _entity.setup_entity_observers(app, "test", client, index, None)
    factory.assert_called_once_with(client, index)
    handlers = [c.args[1] for c in ws.on_event.call_args_list if c.args[0] == "state_changed"]
    assert len(handlers) == 1
    return SimpleNamespace(
        app=app, client=client, index=index, ws=ws, monitor=monitor, convert=convert, on_state_changed=handlers[0]
    )


async def test_forwards_visible_sensor_events_and_removals_only(observer):
    observer.client.hidden_entity_ids_loaded = False
    await observer.on_state_changed(_event())
    observer.client.hidden_entity_ids_loaded = True
    observer.app.state.hidden_entity_ids = {"binary_sensor.hidden"}
    await observer.on_state_changed(_event("binary_sensor.hidden"))
    await observer.on_state_changed(_event("light.kitchen"))
    observer.monitor.on_state_changed.assert_not_called()

    for event in (_event(), _event(new="off"), _event(new=None)):
        await observer.on_state_changed(event)
        assert observer.monitor.on_state_changed.call_args.args[0] is event
    assert observer.monitor.on_state_changed.call_count == 3
    observer.index.remove_async.assert_awaited_with(_SENSOR)


async def test_monitor_failure_does_not_skip_indexing(observer):
    observer.monitor.on_state_changed.side_effect = RuntimeError("monitor failed")
    await observer.on_state_changed(_event())
    observer.convert.assert_called_once()


@pytest.mark.parametrize("stop_fails", [False, True])
async def test_shutdown_disarms_events_and_drains_monitor_before_websocket_close(observer, monkeypatch, stop_fails):
    monkeypatch.setattr("app.cache.vector_store.close_vector_store", Mock())
    monkeypatch.setattr("app.db.schema.close_db", AsyncMock())
    monkeypatch.setattr("app.ha_client.persons.get_person_directory", lambda: SimpleNamespace(aclose=AsyncMock()))
    order = []

    async def stop():
        await observer.on_state_changed(_event())
        order.append("stop")
        if stop_fails:
            raise RuntimeError("stop failed")

    observer.monitor.stop.side_effect = stop
    observer.ws.disconnect.side_effect = lambda: order.append("disconnect")
    await _shutdown._teardown_steps(observer.app)
    assert order == ["stop", "disconnect"]
    observer.monitor.on_state_changed.assert_not_called()
    assert observer.app.state.timer_escalation_monitor is None
