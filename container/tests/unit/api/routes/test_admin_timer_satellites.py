"""Discovery for the admin timer origin picker."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.routes.admin import _timers

pytestmark = pytest.mark.asyncio


@pytest.fixture
def visible(monkeypatch):
    check = AsyncMock(return_value=True)
    monkeypatch.setattr(_timers, "entity_is_visible", check)
    return check


def _request(entries, states, links):
    index = SimpleNamespace(list_entries_async=AsyncMock(return_value=entries))
    ha = SimpleNamespace(
        cached_device_id_for_entity=Mock(side_effect=links.get),
        get_states=AsyncMock(return_value=states),
        render_template=AsyncMock(return_value="Kitchen"),
    )
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(ha_client=ha, entity_index=index)))


async def test_groups_fresh_status_by_device_without_template_id_lookups(visible):
    first = "assist_satellite.a"
    second = "assist_satellite.b"
    third = "assist_satellite.c"
    request = _request(
        [SimpleNamespace(entity_id=second, area="hall"), SimpleNamespace(entity_id=first, area="hall")],
        [
            {"entity_id": second, "state": "unavailable", "attributes": {"supported_features": 0}},
            {"entity_id": first, "state": "idle", "attributes": {"supported_features": 3}},
            {"entity_id": third, "state": "listening", "attributes": {"supported_features": 1}},
        ],
        {second: "dev1", first: "dev1", third: "dev2"},
    )
    ha = request.app.state.ha_client
    ha.render_template.side_effect = ["Zone 2", "alpha"]
    result = await _timers.get_timer_satellites(request)
    assert result == {
        "satellites": [
            {
                "device_id": "dev2",
                "label": "alpha",
                "assist_satellites": [
                    {
                        "entity_id": third,
                        "area_id": None,
                        "available": True,
                        "supports_announce": True,
                        "supports_start_conversation": False,
                    }
                ],
            },
            {
                "device_id": "dev1",
                "label": "Zone 2",
                "assist_satellites": [
                    {
                        "entity_id": first,
                        "area_id": "hall",
                        "available": True,
                        "supports_announce": True,
                        "supports_start_conversation": True,
                    },
                    {
                        "entity_id": second,
                        "area_id": "hall",
                        "available": False,
                        "supports_announce": False,
                        "supports_start_conversation": False,
                    },
                ],
            },
        ]
    }
    ha.get_states.assert_awaited_once_with()
    assert ha.render_template.await_count == 2
    assert all("origin_device_id" in call.kwargs["variables"] for call in ha.render_template.await_args_list)
    assert visible.await_count == 3


async def test_hidden_and_denied_entities_cannot_return_through_states(visible):
    indexed = "assist_satellite.indexed"
    denied = "assist_satellite.denied"
    hidden = "assist_satellite.hidden"
    request = _request(
        [SimpleNamespace(entity_id=indexed)],
        [{"entity_id": indexed}, {"entity_id": denied}, {"entity_id": hidden}],
        {indexed: "dev1", denied: "dev2"},
    )
    visible.side_effect = lambda agent, entity, index, **kwargs: entity == hidden
    assert await _timers.get_timer_satellites(request) == {"satellites": []}
    for entity in (indexed, denied, hidden):
        visible.assert_any_await(
            "timer-agent", entity, request.app.state.entity_index, fail_closed_on_metadata_gap=True
        )
    request.app.state.ha_client.render_template.assert_not_awaited()


async def test_default_timer_visibility_includes_indexed_satellite(db_repository):
    entity = "assist_satellite.kitchen"
    request = _request([SimpleNamespace(entity_id=entity, area="kitchen")], [], {entity: "dev1"})
    result = await _timers.get_timer_satellites(request)
    assert result["satellites"][0]["assist_satellites"][0]["entity_id"] == entity


async def test_failed_visibility_check_fails_closed(visible):
    entity = "assist_satellite.test"
    request = _request([SimpleNamespace(entity_id=entity)], [], {entity: "dev1"})
    visible.side_effect = RuntimeError("visibility unavailable")
    assert await _timers.get_timer_satellites(request) == {"satellites": []}
    request.app.state.ha_client.render_template.assert_not_awaited()


@pytest.mark.parametrize("failed", [False, True])
async def test_missing_state_ignores_stale_status_and_keeps_indexed_template_fallback(visible, failed):
    entity = "assist_satellite.kitchen"
    entry = SimpleNamespace(entity_id=entity, area="kitchen", state="idle", supported_features=3)
    request = _request([entry], [], {})
    ha = request.app.state.ha_client
    if failed:
        ha.get_states.side_effect = OSError("offline")
    ha.render_template.side_effect = ["dev1", "Kitchen"]
    result = await _timers.get_timer_satellites(request)
    assert result["satellites"][0]["assist_satellites"] == [
        {
            "entity_id": entity,
            "area_id": "kitchen",
            "available": None,
            "supports_announce": None,
            "supports_start_conversation": None,
        }
    ]
    ha.render_template.assert_any_await("{{ device_id(entity_id) }}", variables={"entity_id": entity})


async def test_malformed_states_and_invalid_entity_ids_are_safe(visible):
    entity = "assist_satellite.valid"
    request = _request(
        [],
        [
            None,
            {"entity_id": []},
            {"entity_id": "assist_satellite.invalid!"},
            {"entity_id": "media_player.unrelated"},
            {"entity_id": entity, "state": [], "attributes": "invalid"},
        ],
        {entity: "dev1"},
    )
    request.app.state.entity_index = None
    result = await _timers.get_timer_satellites(request)
    assert result["satellites"][0]["assist_satellites"] == [
        {
            "entity_id": entity,
            "area_id": None,
            "available": None,
            "supports_announce": None,
            "supports_start_conversation": None,
        }
    ]
    visible.assert_awaited_once_with("timer-agent", entity, None, fail_closed_on_metadata_gap=True)
