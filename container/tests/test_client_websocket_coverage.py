"""Verify HA WebSocket subscriptions, correlated replies and reconnection behavior."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import aiohttp
import pytest

from app.ha_client import websocket as ws


def _text(payload):
    return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(payload))


@pytest.fixture
def socket():
    return SimpleNamespace(
        closed=False, receive_json=AsyncMock(), send_json=AsyncMock(), close=AsyncMock(), receive=AsyncMock()
    )


@pytest.fixture
def session(monkeypatch, socket):
    session = SimpleNamespace(closed=False, close=AsyncMock(), ws_connect=AsyncMock(return_value=socket))
    monkeypatch.setattr(ws.SettingsRepository, "get_value", AsyncMock(return_value="https://ha.invalid/"))
    monkeypatch.setattr(ws, "get_ha_token", AsyncMock(return_value="example"))
    monkeypatch.setattr(ws.aiohttp, "TCPConnector", Mock())
    monkeypatch.setattr(ws.aiohttp, "ClientSession", Mock(return_value=session))
    return session


@pytest.mark.parametrize("timeout", [False, True])
async def test_handshake_only_subscribes_after_authentication(socket, session, timeout):
    client = ws.HAWebSocketClient()
    client.on_event("state_changed", Mock())
    socket.receive_json.side_effect = [{"type": "auth_required"}, TimeoutError if timeout else {"type": "auth_ok"}]
    assert await client.connect() is (not timeout)
    session.ws_connect.assert_awaited_once_with("wss://ha.invalid/api/websocket", heartbeat=ws.HEARTBEAT_INTERVAL)
    sent = [call({"type": "auth", "access_token": "example"})]
    if not timeout:
        assert await client.subscribe_events() == 2
        sent.extend(
            [
                call({"id": 1, "type": "subscribe_events", "event_type": "state_changed"}),
                call({"id": 2, "type": "subscribe_events"}),
            ]
        )
        await client.disconnect()
    assert socket.send_json.await_args_list == sent
    socket.close.assert_awaited_once()
    session.close.assert_awaited_once()


@pytest.fixture
def connected(socket):
    client = ws.HAWebSocketClient()
    client._ws = socket
    client._running = True
    return client


async def test_interleaved_event_and_command_resolve_only_matching_waiters(connected, socket):
    event = {"event_type": "state_changed", "data": {"entity_id": "light.desk", "new_state": {"state": "on"}}}
    stale = connected.register_state_waiter("light.desk")
    stale.cancel()
    matching = connected.register_state_waiter("light.desk", expected="on")
    connected.on_event("state_changed", Mock(side_effect=RuntimeError))
    callback = AsyncMock()
    connected.on_event("state_changed", callback)
    socket.receive.side_effect = [
        _text({"type": "result", "id": 99, "success": True, "result": "unrelated"}),
        _text({"type": "event", "event": event}),
        _text({"type": "result", "id": 1, "success": True, "result": {"state": "on"}}),
        _text({"type": "result", "id": 1, "success": True, "result": "duplicate"}),
        SimpleNamespace(type=aiohttp.WSMsgType.CLOSED),
    ]

    async def dispatch(payload):
        await connected._receive_loop()

    socket.send_json.side_effect = dispatch
    assert await connected.send_command("get_states") == {"state": "on"}
    assert matching.result() == "on"
    assert ws.state_matches_expected(matching.result(), None)
    assert not connected._pending_responses
    assert not connected._state_waiters
    callback.assert_awaited_once_with(event)


async def test_cancelled_event_callback_stops_receive_loop(connected, socket):
    connected.on_event("timer", AsyncMock(side_effect=asyncio.CancelledError))
    socket.receive.return_value = _text({"type": "event", "event": {"event_type": "timer"}})
    with pytest.raises(asyncio.CancelledError):
        await connected._receive_loop()
    socket.receive.assert_awaited_once()


async def test_drop_keeps_reconnect_enabled_and_clears_outstanding_replies(connected, socket):
    loop = asyncio.get_running_loop()
    answered = loop.create_future()
    answered.set_result("ok")
    pending = loop.create_future()
    connected._pending_responses.update({1: answered, 2: pending})
    await connected.drop_connection()
    assert connected._running
    assert not connected.is_connected()
    assert answered.result() == "ok"
    with pytest.raises(ws.WebSocketResetError):
        await pending
    await connected.disconnect()
    await connected.drop_connection()
    socket.close.assert_awaited_once()


@pytest.mark.parametrize("cancel", [False, True])
async def test_reconnect_respects_configured_backoff_and_shutdown_during_pause(connected, monkeypatch, cancel):
    async def pause(delay):
        if delay == ws.RECONNECT_PAUSE_DURATION:
            if cancel:
                raise asyncio.CancelledError
            await connected.disconnect()

    sleep = AsyncMock(side_effect=pause)
    monkeypatch.setattr(ws, "asyncio", SimpleNamespace(sleep=sleep, CancelledError=asyncio.CancelledError))
    monkeypatch.setattr(ws.SettingsRepository, "get_value", AsyncMock(return_value="0.1"))
    monkeypatch.setattr(ws.random, "uniform", lambda *args: 0)
    monkeypatch.setattr(ws, "MAX_RECONNECT_ATTEMPTS", 2)
    monkeypatch.setattr(connected, "connect", AsyncMock(side_effect=[OSError, False]))
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await connected._reconnect_loop()
    else:
        assert not await connected._reconnect_loop()
    assert sleep.await_args_list == [call(0.1), call(0.1), call(ws.RECONNECT_PAUSE_DURATION)]


async def test_reconnect_continues_after_listener_error(connected):
    observed = asyncio.Event()

    async def refresh():
        observed.set()

    connected.on_reconnect(Mock(side_effect=RuntimeError))
    connected.on_reconnect(refresh)
    connected._notify_reconnected()
    await asyncio.wait_for(observed.wait(), timeout=1)


def test_invalid_alias_rows_are_excluded():
    assert (
        ws.parse_entity_registry_aliases([{"aliases": ["Unknown"]}, {"entity_id": "light.desk", "aliases": "invalid"}])
        == {}
    )
