"""Native timer-list service envelopes and the dispatch double-execution guard."""

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.ha_client.action_marker import track_ha_actions
from app.ha_client.rest import HARestClient, allow_internal_ha_service_calls

LIST_ID = "timer_list.kitchen"


@pytest.mark.parametrize(
    ("service", "data", "response"),
    [
        ("get_timers", {}, {"timers": [{"timer_id": "t1", "status": "active"}]}),
        ("create_timer", {"duration": "00:05:00", "name": "Tea"}, {"timer_id": "t1"}),
        ("add_time", {"timer_id": "t1", "duration": 60}, None),
    ],
)
async def test_native_timer_service_response_and_action_marker(service, data, response):
    expected = {LIST_ID: response} if response is not None else []

    def reply(request):
        assert marker.started is (service != "get_timers")
        assert request.url.path == f"/api/services/timer_list/{service}"
        assert request.url.query == (b"return_response" if response is not None else b"")
        assert json.loads(request.content) == {"entity_id": LIST_ID, **data}
        envelope = {"changed_states": [], "service_response": expected} if response is not None else []
        return httpx.Response(200, json=envelope)

    client = HARestClient()
    async with httpx.AsyncClient(base_url="http://ha.test", transport=httpx.MockTransport(reply)) as http:
        client._client = http
        with allow_internal_ha_service_calls("timer-agent"), track_ha_actions() as marker:
            result = await client.call_service(
                "timer_list", service, LIST_ID, data, return_response=response is not None
            )
    assert result == expected


@pytest.mark.parametrize("service", ["create_timer", "add_time"])
async def test_lost_timer_response_never_replays_over_websocket(service):
    requests = []

    def lose_response(request):
        requests.append(request)
        raise httpx.ReadTimeout("Response lost after Home Assistant accepted the timer")

    client = HARestClient()
    ws = MagicMock()
    ws.is_connected.return_value = True
    ws.call_service = AsyncMock()
    client._state_observer = ws
    data = {"duration": 60} if service == "create_timer" else {"timer_id": "t1", "duration": 60}
    async with httpx.AsyncClient(base_url="http://ha.test", transport=httpx.MockTransport(lose_response)) as http:
        client._client = http
        with (
            allow_internal_ha_service_calls("timer-agent"),
            track_ha_actions() as marker,
            pytest.raises(httpx.ReadTimeout),
        ):
            await client.call_service("timer_list", service, LIST_ID, data, return_response=service == "create_timer")
    assert marker.started
    assert len(requests) == 1
    ws.call_service.assert_not_awaited()
