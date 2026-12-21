"""Device links share the entity registry snapshot used for visibility and names."""

import time
from unittest.mock import AsyncMock, Mock, patch

from app.ha_client.rest import HARestClient
from app.ha_client.websocket import EntityRegistryInfo, HAWebSocketClient, parse_entity_registry_rows


def test_registry_device_links_ignore_hidden_disabled_and_malformed_rows():
    info = parse_entity_registry_rows(
        [
            None,
            {"entity_id": "assist_satellite.room", "device_id": "unit_1"},
            {"entity_id": "media_player.room", "device_id": "unit_1"},
            {"entity_id": "media_player.hidden", "device_id": "unit_2", "hidden_by": "user"},
            {"entity_id": "assist_satellite.disabled", "device_id": "unit_2", "disabled_by": "integration"},
            {"entity_id": "light.room", "device_id": "unit_1"},
            {"entity_id": "assist_satellite.", "device_id": "unit_1"},
            {"entity_id": "media_player.bad.name", "device_id": "unit_1"},
            {"entity_id": "media_player.missing"},
            {"entity_id": "media_player.invalid", "device_id": ["unit_2"]},
            {"entity_id": "media_player.blank", "device_id": " "},
        ]
    )
    assert info.device_ids == {"assist_satellite.room": "unit_1", "media_player.room": "unit_1"}
    assert info.hidden_ids == {"media_player.hidden", "assist_satellite.disabled"}
    assert "light.room" in info.entity_ids


def test_entities_by_device_caches_sorted_visible_members_per_snapshot():
    info = EntityRegistryInfo(
        device_ids={
            "media_player.den": "den",
            "media_player.hidden": "den",
            "media_player.loft": "loft",
            "assist_satellite.den": "den",
            "number.disabled": "other",
        },
        hidden_ids=frozenset({"media_player.hidden", "number.disabled"}),
    )
    members = info.entities_by_device
    assert members == {"den": ("assist_satellite.den", "media_player.den"), "loft": ("media_player.loft",)}
    assert info.entities_by_device is members


async def test_cached_device_id_tracks_registry_refresh_without_extra_calls():
    client = HARestClient()
    ws = Mock(spec=HAWebSocketClient)
    ws.is_connected.return_value = True
    satellite = "assist_satellite.room"
    player = "media_player.room"
    ws.get_entity_registry = AsyncMock(
        side_effect=[
            parse_entity_registry_rows([{"entity_id": satellite, "device_id": "old"}]),
            None,
            parse_entity_registry_rows(
                [{"entity_id": satellite, "device_id": "new"}, {"entity_id": player, "device_id": "new"}]
            ),
            parse_entity_registry_rows([{"entity_id": player, "device_id": "new", "hidden_by": "user"}]),
        ]
    )
    client.set_state_observer(ws)
    assert client.cached_device_id_for_entity(satellite) is None
    assert client.cached_entities_for_device("old") is None
    ws.get_entity_registry.assert_not_called()

    await client.get_hidden_entity_ids()
    assert client.cached_device_id_for_entity(satellite) == "old"
    assert client.cached_device_id_for_entity(player) is None
    original = client.cached_entities_for_device("old")
    assert original == (satellite,)
    assert client.cached_entities_for_device("old") is original
    assert client.cached_entities_for_device("new") == ()
    ws.get_entity_registry.assert_awaited_once()

    client.clear_area_registry_cache()
    assert client.cached_device_id_for_entity(satellite) is None
    assert client.cached_entities_for_device("old") is None
    await client.get_entity_registry()
    assert client.cached_device_id_for_entity(satellite) is None
    assert client.cached_entities_for_device("old") is None
    await client.get_entity_registry()
    assert client.cached_device_id_for_entity(satellite) == "new"
    assert client.cached_device_id_for_entity(player) == "new"
    refreshed = client.cached_entities_for_device("new")
    assert refreshed == (satellite, player)
    assert client.cached_entities_for_device("new") is refreshed
    assert client.cached_entities_for_device("old") == ()

    with patch("app.ha_client.rest.time") as clock:
        clock.monotonic.return_value = time.monotonic() + client._registry_cache_ttl_sec + 1
        assert client.cached_device_id_for_entity(satellite) is None
        assert client.cached_entities_for_device("new") is None
    await client.get_entity_registry()
    assert client.cached_device_id_for_entity(satellite) is None
    assert client.cached_device_id_for_entity(player) is None
    assert client.cached_entities_for_device("new") is None
    assert ws.get_entity_registry.await_count == 4
