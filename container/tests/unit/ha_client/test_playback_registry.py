"""Playback identities come from a single unexpired HA registry snapshot."""

from unittest.mock import AsyncMock, Mock

import pytest

from app.ha_client.rest import HARestClient
from app.ha_client.websocket import HAWebSocketClient, MediaPlayerLinkIssue, parse_entity_registry_rows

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


def _issues(*rows):
    return parse_entity_registry_rows(list(rows)).media_player_link_issues


def test_link_issue_source_hidden():
    issues = _issues(
        _row(MA, PLAYER, "music_assistant"),
        _row(PLAYER, "aabbccddeeff-media_player-speaker", hidden_by="user"),
    )
    assert issues == {MA: MediaPlayerLinkIssue(PLAYER, "source_hidden")}


def test_link_issue_source_disabled():
    issues = _issues(
        _row(MA, PLAYER, "music_assistant"),
        _row(PLAYER, "aabbccddeeff-media_player-speaker", disabled_by="user"),
    )
    assert issues[MA].reason == "source_hidden"


def test_link_issue_source_not_registered_and_ma_source():
    other_ma = "media_player.other_ma"
    issues = _issues(
        _row(MA, "media_player.unknown", "music_assistant"),
        _row(other_ma, MA, "music_assistant"),
    )
    assert issues == {
        MA: MediaPlayerLinkIssue("media_player.unknown", "source_not_registered"),
        other_ma: MediaPlayerLinkIssue(MA, "source_not_registered"),
    }


def test_link_issue_mac_ambiguous_lists_sorted_candidates():
    issues = _issues(
        _row("media_player.zeta", "aabbccddeeff-media_player-a"),
        _row("media_player.alpha", "aabbccddeeff-media_player-b"),
        _row(MA, "AA:BB:CC:DD:EE:FF", "music_assistant"),
    )
    assert issues == {
        MA: MediaPlayerLinkIssue("AA:BB:CC:DD:EE:FF", "mac_ambiguous", ("media_player.alpha", "media_player.zeta"))
    }


def test_link_issue_mac_without_esphome_player():
    issues = _issues(
        _row(PLAYER, "aabbccddeeff-media_player-speaker"),
        _row(MA, "112233445566", "music_assistant"),
    )
    assert issues == {MA: MediaPlayerLinkIssue("112233445566", "mac_without_esphome_player")}


@pytest.mark.parametrize("uid", ["sendspin-aabbccddeeff", "Kitchen", "aabbccddeeff-extra"])
def test_link_issue_unrecognized_player_id(uid):
    assert _issues(_row(MA, uid, "music_assistant")) == {MA: MediaPlayerLinkIssue(uid, "unrecognized_player_id")}


def test_linked_and_non_music_assistant_players_have_no_issue():
    registry = parse_entity_registry_rows(
        [
            _row(PLAYER, "aabbccddeeff-media_player-speaker"),
            _row(MA, PLAYER, "music_assistant"),
            _row("media_player.sendspin", "AA:BB:CC:DD:EE:FF", "music_assistant"),
            _row("media_player.cast", "not-a-link", "cast"),
        ]
    )
    assert registry.media_player_sources == {MA: (PLAYER,), "media_player.sendspin": (PLAYER,)}
    assert registry.media_player_link_issues == {}


@pytest.mark.parametrize("flag", ["hidden_by", "disabled_by"])
def test_hidden_music_assistant_players_are_not_listed_as_issues(flag):
    assert _issues(_row(MA, "sendspin-x", "music_assistant", **{flag: "user"})) == {}
