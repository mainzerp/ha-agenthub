"""Playback identities come from a single unexpired HA registry snapshot."""

from unittest.mock import AsyncMock, Mock

import pytest

from app.ha_client.rest import HARestClient
from app.ha_client.websocket import HAWebSocketClient, parse_entity_registry_rows

SATELLITE = "assist_satellite.kitchen"
PLAYER = "media_player.local"
MA = "media_player.imported"
VOLUME = "number.renamed"


def _row(eid, uid, platform="esphome", **extra):
    return {
        "entity_id": eid,
        "unique_id": uid,
        "platform": platform,
        "device_id": "ma" if platform == "music_assistant" else "screen",
        "name": "Kitchen",
        **extra,
    }


@pytest.mark.parametrize(
    "volume_uid",
    [
        "aabbccddeeff-number-assistant_volume",
        "aabbccddeeff-number-Assistant Volume",
        "AA:BB:CC:DD:EE:FF/0/number/Assistant Volume",
    ],
)
async def test_playback_metadata_survives_renames_and_expires_with_registry(volume_uid):
    client = HARestClient()
    ws = Mock(spec=HAWebSocketClient)
    ws.is_connected.return_value = True
    snapshot = parse_entity_registry_rows(
        [
            _row(MA, PLAYER, "music_assistant"),
            _row(SATELLITE, "satellite"),
            _row(PLAYER, "aabbccddeeff-media_player-speaker"),
            _row(VOLUME, volume_uid),
        ]
    )
    ws.get_entity_registry = AsyncMock(side_effect=[snapshot, None])
    client.set_state_observer(ws)
    await client.get_entity_registry()
    assert client.cached_entities_for_device("screen") == (SATELLITE, PLAYER, VOLUME)
    assert client.cached_device_id_for_entity(MA) == "ma"
    assert client.cached_entity_platform(MA) == "music_assistant"
    assert client.cached_entity_platform(SATELLITE) == "esphome"
    assert client.cached_media_player_sources(MA) == (PLAYER,)
    assert client.cached_media_player_sources(PLAYER) == ()
    assert client.cached_is_assistant_volume(VOLUME)
    ws.get_entity_registry.assert_awaited_once()

    client.clear_area_registry_cache()
    assert await client.get_entity_registry() is snapshot
    assert client.cached_entity_platform(MA) is None
    assert client.cached_media_player_sources(MA) == ()
    assert not client.cached_is_assistant_volume(VOLUME)
    assert ws.get_entity_registry.await_count == 2


def test_sendspin_requires_an_exact_unambiguous_mac():
    player = _row(PLAYER, "aabbccddeeff/0/media_player/Speaker")
    ma = _row(MA, "AA:BB:CC:DD:EE:FF", "music_assistant")
    assert parse_entity_registry_rows([player, ma]).media_player_sources == {MA: (PLAYER,)}
    second = _row("media_player.other", "aabbccddeeff-media_player-other")
    assert not parse_entity_registry_rows([player, second, ma]).media_player_sources
    for uid in ("112233445566", "sendspin-aabbccddeeff", "Kitchen", "media_player.unknown", MA, None):
        assert not parse_entity_registry_rows([player, _row(MA, uid, "music_assistant")]).media_player_sources


@pytest.mark.parametrize("flag", ["hidden_by", "disabled_by"])
def test_hidden_and_disabled_entities_cannot_participate_in_links(flag):
    rows = [
        _row(MA, PLAYER, "music_assistant"),
        _row(PLAYER, "aabbccddeeff-media_player-speaker", **{flag: "user"}),
        _row(VOLUME, "aabbccddeeff-number-assistant_volume", **{flag: "user"}),
    ]
    registry = parse_entity_registry_rows(rows)
    assert registry.platforms == {MA: "music_assistant"}
    assert registry.device_ids == {MA: "ma"}
    assert not registry.media_player_sources
    assert not registry.assistant_volume_ids


def test_number_name_and_suffix_do_not_establish_volume_identity():
    rows = [
        _row("number.assistant_volume", "aabbccddeeff-number-volume", name="Assistant Volume"),
        _row("number.other", "aabbccddeeff-number-assistant_volume", "template"),
        _row("number.media", "aabbccddeeff/0/number/Media Volume"),
        _row("number.child", "aabbccddeeff/1/number/Assistant Volume"),
        _row("number.invalid", None),
    ]
    registry = parse_entity_registry_rows(rows)
    assert not registry.assistant_volume_ids
    assert not registry.device_ids
