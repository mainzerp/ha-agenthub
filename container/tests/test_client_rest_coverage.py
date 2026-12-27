"""REST fallback, registry consistency and post-action verification against a simulated HA."""

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app.ha_client import rest
from app.ha_client.websocket import EntityRegistryInfo, HAWebSocketClient

_URL = "http://ha.invalid"
_LIGHT = "light.hall"


@pytest.fixture
async def client():
    ha = rest.HARestClient()
    ha._client = httpx.AsyncClient(base_url=_URL)
    try:
        yield ha
    finally:
        await ha.close()


@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_refresh_replaces_the_old_host_even_if_close_fails(monkeypatch, error):
    ha = rest.HARestClient()
    old = ha._client = AsyncMock()
    old.aclose.side_effect = error
    monkeypatch.setattr(rest.SettingsRepository, "get_value", AsyncMock(return_value=f"{_URL}/"))
    monkeypatch.setattr(rest, "get_auth_headers", AsyncMock(return_value={"Authorization": "Bearer renewed"}))
    try:
        if error is asyncio.CancelledError:
            with pytest.raises(error):
                await ha._refresh_headers()
        else:
            await ha._refresh_headers()
        old.aclose.assert_awaited_once()
        assert ha._client.build_request("GET", "/api/").url == httpx.URL(f"{_URL}/api/")
        assert ha._client.headers["Authorization"] == "Bearer renewed"
    finally:
        await ha.close()


async def test_connection_checks_distinguish_rejected_credentials_from_no_route(client, respx_mock):
    route = respx_mock.get(f"{_URL}/api/").respond(401)
    assert not await client.test_connection()
    assert await client.is_reachable()
    route.mock(side_effect=httpx.ReadTimeout("slow"))
    assert await client.is_reachable()
    route.mock(side_effect=httpx.ConnectTimeout("offline"))
    assert not await client.is_reachable()
    assert not await rest.test_ha_connection(_URL, "example")


async def test_services_grouped_by_domain_and_missing_automation_is_distinct_from_error(client, respx_mock):
    light = {"turn_on": {"fields": {"brightness": {}}}}
    respx_mock.get(f"{_URL}/api/services").respond(
        200, json=[{"domain": "light", "services": light}, {"domain": "fan"}]
    )
    assert await client.get_services() == {"light": light, "fan": {}}
    route = respx_mock.get(f"{_URL}/api/config/automation/config/17")
    route.respond(200, json={"alias": "evening"})
    assert await client.get_automation_config("17") == {"alias": "evening"}
    route.respond(404)
    assert await client.get_automation_config("17") is None
    route.respond(403)
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_automation_config("17")


@pytest.mark.parametrize("payload", [[], {"calendar.family": ["invalid"]}, {"calendar.family": {"events": "invalid"}}])
async def test_calendar_rejects_malformed_service_results(client, payload, monkeypatch):
    monkeypatch.setattr(client, "call_service", AsyncMock(return_value=payload))
    assert await client.get_calendar_events("calendar.family", "2026-03-01", "2026-03-02") == []


@pytest.mark.parametrize("connected", [True, False])
async def test_unavailable_fallback_preserves_original_transport_error(client, respx_mock, connected):
    observer = Mock(spec=HAWebSocketClient)
    observer.is_connected.return_value = connected
    observer.call_service.return_value = None
    client.set_state_observer(observer)
    error = httpx.ConnectError("unreachable")
    route = respx_mock.post(f"{_URL}/api/services/light/toggle").mock(side_effect=error)
    with rest.mark_verified_ha_service_call("test"), pytest.raises(httpx.ConnectError, match="unreachable"):
        await client.call_service("light", "toggle", _LIGHT)
    assert route.call_count == 1
    assert observer.call_service.await_count == int(connected)


@pytest.mark.parametrize(
    "method,args",
    [
        ("is_reachable", ()),
        ("get_user_language", ()),
        ("render_template", ("hello",)),
        ("call_service", ("light", "toggle", _LIGHT)),
    ],
)
async def test_cancelled_requests_propagate_without_fallback(client, monkeypatch, method, args):
    observer = Mock(spec=HAWebSocketClient)
    observer.is_connected.return_value = method != "is_reachable"
    client.set_state_observer(observer)
    monkeypatch.setattr(client._client, "request", AsyncMock(side_effect=asyncio.CancelledError))
    with rest.mark_verified_ha_service_call("test"), pytest.raises(asyncio.CancelledError):
        await getattr(client, method)(*args)
    observer.call_service.assert_not_awaited()


async def test_device_lookup_ignores_incomplete_rows_and_reuses_last_good_names(client, respx_mock):
    route = respx_mock.post(f"{_URL}/api/template")
    route.respond(200, text=json.dumps([{"id": _LIGHT, "name": "Lamp"}, {"name": "Missing ID"}, {"id": "fan.desk"}]))
    assert await client.get_device_names() == {_LIGHT: "Lamp"}
    route.respond(200, text=json.dumps([{"id": "d", "area": "hall"}, {"name": "Unknown"}]))
    assert await client.get_device_registry() == {"d": {"name": None, "area_id": "hall"}}
    client.clear_area_registry_cache()
    route.respond(503)
    assert await client.get_device_names() == {_LIGHT: "Lamp"}
    route.respond(200, text="[]")
    assert await client.get_device_names() == {}


async def test_registry_failure_keeps_visibility_and_aliases_until_a_fresh_snapshot(client):
    ws = Mock(spec=HAWebSocketClient)
    ws.is_connected.return_value = True
    client.set_state_observer(ws)
    hidden = "binary_sensor.timer_ringing"
    original = EntityRegistryInfo(
        entity_ids=frozenset({_LIGHT}),
        hidden_ids=frozenset({hidden}),
        timer_ringing_ids=frozenset({hidden}),
        device_ids={hidden: "d"},
    )
    ws.get_entity_registry.side_effect = [original, OSError, EntityRegistryInfo(entity_ids=frozenset({_LIGHT}))]
    ws.get_entity_aliases.side_effect = [{_LIGHT: ["Entry"]}, OSError, {}]
    assert await client.get_entity_aliases() == {_LIGHT: ["Entry"]}
    assert client.timer_ringing_device_hint(hidden) is None
    client.clear_area_registry_cache()
    assert await client.get_entity_aliases() == {_LIGHT: ["Entry"]}
    assert client.timer_ringing_device_hint(hidden) is None
    assert await client.get_entity_aliases() == {}
    assert await client.get_hidden_entity_ids() == set()
    assert ws.get_entity_registry.await_count == 3


async def test_cancelled_alias_read_does_not_cache_an_empty_lookup(client):
    ws = Mock(spec=HAWebSocketClient)
    ws.is_connected.return_value = True
    ws.get_entity_registry.return_value = EntityRegistryInfo(entity_ids=frozenset({_LIGHT}))
    ws.get_entity_aliases.side_effect = [asyncio.CancelledError, {_LIGHT: ["Ceiling"]}]
    client.set_state_observer(ws)
    with pytest.raises(asyncio.CancelledError):
        await client.get_entity_aliases()
    assert not client.has_registry_data("entity_aliases")
    assert await client.get_entity_aliases() == {_LIGHT: ["Ceiling"]}


async def test_history_treats_naive_boundaries_as_utc_and_returns_no_data_after_close(client, respx_mock):
    route = respx_mock.get().respond(200, json=[[{"state": "on"}]])
    start = datetime(2026, 1, 1)
    result = await client.get_history_period(start, end_time_utc=datetime(2026, 1, 2), entity_id=_LIGHT)
    assert result == [[{"state": "on"}]]
    url = route.calls.last.request.url
    assert url.path == "/api/history/period/2026-01-01T00:00:00+00:00"
    assert url.params["end_time"] == "2026-01-02T00:00:00+00:00"
    assert url.params["filter_entity_id"] == _LIGHT
    await client.close()
    assert await client.get_history_period(start) == []
    assert route.call_count == 1


@pytest.fixture
def observer(client):
    ws = HAWebSocketClient()
    ws._running = True
    ws._ws = Mock(closed=False, close=AsyncMock())
    client.set_state_observer(ws)
    return ws


@pytest.mark.parametrize("error", [asyncio.CancelledError, RuntimeError])
async def test_failed_trigger_removes_only_its_own_waiter(client, observer, error):
    first = observer.register_state_waiter(_LIGHT, expected="off")
    with pytest.raises(error):
        async with client.expect_state(_LIGHT, expected="on"):
            raise error
    assert observer._state_waiters[_LIGHT] == [(first, "off")]
    observer.cancel_state_waiter(_LIGHT, first)


@pytest.mark.parametrize("failure", ["reset", "registration"])
async def test_state_verification_recovers_from_websocket_and_poll_failures(client, observer, monkeypatch, failure):
    if failure == "registration":
        monkeypatch.setattr(observer, "register_state_waiter", Mock(side_effect=RuntimeError))
    poll = AsyncMock(side_effect=[httpx.ReadTimeout("later"), {"state": "on"}])
    monkeypatch.setattr(client, "get_state", poll)
    async with client.expect_state(_LIGHT, expected="on", poll_interval=0) as result:
        if failure == "reset":
            await observer.drop_connection()
    assert result == {"new_state": "on"}
    assert poll.await_count == 2
    assert not observer._state_waiters


@pytest.mark.parametrize("stage", ["registration", "wait", "poll"])
async def test_verification_cancellation_propagates_at_every_stage(client, observer, monkeypatch, stage):
    if stage == "registration":
        monkeypatch.setattr(observer, "register_state_waiter", Mock(side_effect=asyncio.CancelledError))
    if stage == "poll":
        client.set_state_observer(None)
    poll = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(client, "get_state", poll)
    with pytest.raises(asyncio.CancelledError):
        async with client.expect_state(_LIGHT, expected="on"):
            if stage == "wait":
                observer._state_waiters[_LIGHT][0][0].cancel()
    assert not observer._state_waiters
    assert poll.await_count == int(stage == "poll")
