"""Admin satellites overview: devices, players, visibility, activity and unlinked Music Assistant players."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.routes.admin import _satellites
from app.ha_client.devices import DeviceDirectory, DeviceOrigin
from app.ha_client.websocket import parse_entity_registry_rows

pytestmark = pytest.mark.asyncio

SAT = "assist_satellite.echo_kitchen"
PLAYER = "media_player.echo_kitchen"
MA = "media_player.echo_kitchen_ma"
SONOS = "media_player.kitchen_sonos"
OTHER_ROOM = "media_player.bedroom_speaker"
VOLUME = "number.echo_kitchen_assistant_volume"
UNLINKED = "media_player.echo_living_room"
ON_DEVICE_MA = "media_player.echo_kitchen_sendspin"
BOTH = {"media-agent": True, "music-agent": True}


def _row(eid, uid, platform, device_id, **extra):
    return {"entity_id": eid, "unique_id": uid, "platform": platform, "device_id": device_id, **extra}


def _registry_rows():
    return [
        _row(SAT, "sat-1", "esphome", "dev1", name="Echo Kitchen"),
        _row(PLAYER, "aabbccddeeff-media_player-echo", "esphome", "dev1"),
        _row(VOLUME, "aabbccddeeff-number-assistant_volume", "esphome", "dev1"),
        _row(MA, PLAYER, "music_assistant", "ma1"),
        _row(ON_DEVICE_MA, "sendspin-5695c4", "music_assistant", "dev1"),
        _row(SONOS, "sonos-1", "sonos", "sonos1"),
        _row(OTHER_ROOM, "sonos-2", "sonos", "sonos2"),
        _row(UNLINKED, "sendspin-5695c4", "music_assistant", "def456"),
    ]


def _entries():
    return [
        SimpleNamespace(entity_id=SAT, friendly_name="Echo Kitchen", area="kitchen"),
        SimpleNamespace(entity_id=PLAYER, friendly_name="Echo Kitchen", area="kitchen"),
        SimpleNamespace(entity_id=MA, friendly_name="Echo Kitchen", area=None),
        SimpleNamespace(entity_id=ON_DEVICE_MA, friendly_name="", area=None),
        SimpleNamespace(entity_id=SONOS, friendly_name="Kitchen Sonos", area="kitchen"),
        SimpleNamespace(entity_id=OTHER_ROOM, friendly_name="Bedroom Speaker", area="bedroom"),
        SimpleNamespace(entity_id=UNLINKED, friendly_name="Echo Living Room", area=None),
    ]


def _states():
    return [
        {"entity_id": SAT, "state": "idle", "attributes": {"supported_features": 3}},
        {"entity_id": PLAYER, "state": "idle"},
        {"entity_id": MA, "state": "playing"},
        {"entity_id": SONOS, "state": "paused"},
        {"entity_id": ON_DEVICE_MA, "state": "unavailable"},
    ]


def _request(rows=None, entries=None, states=None, identities=None, registry_loaded=True):
    registry = parse_entity_registry_rows(_registry_rows() if rows is None else rows)
    all_entries = _entries() if entries is None else entries
    by_id = {e.entity_id: e for e in all_entries}
    index = SimpleNamespace(
        list_entries_async=AsyncMock(return_value=all_entries),
        get_by_id_async=AsyncMock(side_effect=by_id.get),
    )
    if identities is None:
        identities = {UNLINKED: {"manufacturer": "Amazon", "model": "Echo Dot"}}
    ha = SimpleNamespace(
        get_entity_registry=AsyncMock(return_value=registry),
        get_states=AsyncMock(return_value=_states() if states is None else states),
        get_media_player_identities=AsyncMock(return_value=identities),
        hidden_entity_ids_loaded=registry_loaded,
    )
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(ha_client=ha, entity_index=index)))
    return request, ha, index


@pytest.fixture(autouse=True)
def directory(monkeypatch):
    devices = DeviceDirectory()
    devices.replace(
        {"dev1": DeviceOrigin(name="Echo Show Kitchen", area_id="kitchen"), "def456": DeviceOrigin("Dot", "living")},
        {"kitchen": "Kitchen", "living": "Living Room"},
    )
    monkeypatch.setattr(_satellites, "get_device_directory", lambda: devices)
    return devices


@pytest.fixture(autouse=True)
def visible(monkeypatch):
    check = AsyncMock(return_value=True)
    monkeypatch.setattr(_satellites, "entity_is_visible", check)
    return check


@pytest.fixture(autouse=True)
def activity(monkeypatch):
    repo = Mock()
    repo.activity_by_device = AsyncMock(
        return_value={"dev1": {"last_at": "2026-12-19 10:15:00", "last_duration_ms": 1830, "turns": 42}}
    )
    monkeypatch.setattr(_satellites, "TraceSummaryRepository", repo)
    return repo


async def test_no_ha_client_returns_empty_overview():
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    assert await _satellites.get_satellites_overview(request) == {
        "registry_loaded": False,
        "satellites": [],
        "unlinked_music_assistant_players": [],
    }


async def test_full_device_lists_players_by_relation_and_volume(activity):
    request, ha, index = _request()
    result = await _satellites.get_satellites_overview(request)

    assert result["registry_loaded"] is True
    assert [s["device_id"] for s in result["satellites"]] == ["dev1"]
    device = result["satellites"][0]
    assert (device["name"], device["area_id"], device["area_name"], device["available"]) == (
        "Echo Show Kitchen",
        "kitchen",
        "Kitchen",
        True,
    )
    assert device["assist_satellites"] == [
        {
            "entity_id": SAT,
            "name": "Echo Kitchen",
            "state": "idle",
            "available": True,
            "supports_announce": True,
            "supports_start_conversation": True,
            "visible_to": {"timer-agent": True},
        }
    ]
    assert device["players"] == [
        {
            "entity_id": PLAYER,
            "name": "Echo Kitchen",
            "platform": "esphome",
            "state": "idle",
            "available": True,
            "relation": "device",
            "source_entity_id": None,
            "visible_to": BOTH,
        },
        {
            "entity_id": ON_DEVICE_MA,
            "name": ON_DEVICE_MA,
            "platform": "music_assistant",
            "state": "unavailable",
            "available": False,
            "relation": "device",
            "source_entity_id": None,
            "visible_to": BOTH,
        },
        {
            "entity_id": MA,
            "name": "Echo Kitchen",
            "platform": "music_assistant",
            "state": "playing",
            "available": True,
            "relation": "music_assistant",
            "source_entity_id": PLAYER,
            "visible_to": BOTH,
        },
        {
            "entity_id": SONOS,
            "name": "Kitchen Sonos",
            "platform": "sonos",
            "state": "paused",
            "available": True,
            "relation": "room",
            "source_entity_id": None,
            "visible_to": BOTH,
        },
    ]
    assert device["assistant_volume"] == [{"entity_id": VOLUME, "name": VOLUME, "visible_to": BOTH}]
    assert device["activity"] == {
        "last_at": "2026-12-19T10:15:00Z",
        "last_duration_ms": 1830.0,
        "turns": 42,
        "window_days": 7,
    }
    ha.get_entity_registry.assert_awaited_once_with()
    ha.get_states.assert_awaited_once_with()
    index.list_entries_async.assert_awaited_once()
    activity.activity_by_device.assert_awaited_once_with(["dev1"], days=7)


async def test_unlinked_player_reports_reason_identity_and_excludes_satellite_device_players():
    request, ha, _ = _request()
    result = await _satellites.get_satellites_overview(request)
    assert result["unlinked_music_assistant_players"] == [
        {
            "entity_id": UNLINKED,
            "name": "Echo Living Room",
            "player_id": "sendspin-5695c4",
            "reason": "unrecognized_player_id",
            "candidates": [],
            "device_id": "def456",
            "area_id": "living",
            "area_name": "Living Room",
            "manufacturer": "Amazon",
            "model": "Echo Dot",
        }
    ]
    # The Sendspin player on the satellite device is linked by device membership, not diagnosed.
    assert ON_DEVICE_MA not in {row["entity_id"] for row in result["unlinked_music_assistant_players"]}
    ha.get_media_player_identities.assert_awaited_once_with()


async def test_unlinked_players_without_identities_are_sorted():
    rows = [
        *_registry_rows(),
        _row("media_player.aaa", "media_player.gone", "music_assistant", None),
        _row("media_player.bbb", "112233445566", "music_assistant", None),
    ]
    request, ha, _ = _request(rows=rows, entries=[])
    ha.get_media_player_identities.side_effect = RuntimeError("template failed")
    result = await _satellites.get_satellites_overview(request)
    unlinked = result["unlinked_music_assistant_players"]
    assert [(r["entity_id"], r["reason"]) for r in unlinked] == [
        ("media_player.aaa", "source_not_registered"),
        ("media_player.bbb", "mac_without_esphome_player"),
        (UNLINKED, "unrecognized_player_id"),
    ]
    assert all(r["manufacturer"] is None and r["model"] is None for r in unlinked)
    assert unlinked[0]["device_id"] is None
    assert unlinked[0]["area_id"] is None


async def test_identity_lookup_is_skipped_without_unlinked_players():
    rows = [r for r in _registry_rows() if r["entity_id"] not in {UNLINKED, ON_DEVICE_MA}]
    request, ha, _ = _request(rows=rows)
    result = await _satellites.get_satellites_overview(request)
    assert result["unlinked_music_assistant_players"] == []
    ha.get_media_player_identities.assert_not_awaited()


async def test_reports_visibility_false_and_failures(visible):
    async def check(agent_id, entity_id, index, **kwargs):
        if entity_id == SAT:
            return False
        if entity_id == VOLUME and agent_id == "music-agent":
            return False
        if entity_id == SONOS and agent_id == "media-agent":
            raise RuntimeError("rules unavailable")
        return True

    visible.side_effect = check
    request, _, index = _request()
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    assert device["assist_satellites"][0]["visible_to"] == {"timer-agent": False}
    assert device["assistant_volume"][0]["visible_to"] == {"media-agent": True, "music-agent": False}
    sonos = next(p for p in device["players"] if p["entity_id"] == SONOS)
    assert sonos["visible_to"] == {"media-agent": None, "music-agent": True}
    visible.assert_any_await("timer-agent", SAT, index, fail_closed_on_metadata_gap=True)
    visible.assert_any_await("media-agent", PLAYER, index)


async def test_state_failure_degrades_availability_without_error():
    request, ha, _ = _request()
    ha.get_states.side_effect = OSError("offline")
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    assert device["available"] is None
    assert device["assist_satellites"][0]["state"] is None
    assert device["assist_satellites"][0]["available"] is None
    assert device["assist_satellites"][0]["supports_announce"] is None
    assert all(p["state"] is None and p["available"] is None for p in device["players"])


async def test_device_available_false_only_when_all_satellites_unavailable():
    second = "assist_satellite.echo_kitchen_2"
    rows = [*_registry_rows(), _row(second, "sat-2", "esphome", "dev1")]
    both_off = [{"entity_id": SAT, "state": "unavailable"}, {"entity_id": second, "state": "unavailable"}]
    one_on = [{"entity_id": SAT, "state": "unavailable"}, {"entity_id": second, "state": "idle"}]
    one_unknown = [{"entity_id": SAT, "state": "unavailable"}]
    for states, expected in ((both_off, False), (one_on, True), (one_unknown, None)):
        request, _, _ = _request(rows=rows, states=states)
        assert (await _satellites.get_satellites_overview(request))["satellites"][0]["available"] is expected


async def test_activity_absent_and_failing(activity):
    activity.activity_by_device.return_value = {}
    request, _, _ = _request()
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    assert device["activity"] == {"last_at": None, "last_duration_ms": None, "turns": 0, "window_days": 7}

    activity.activity_by_device.side_effect = RuntimeError("db locked")
    request, _, _ = _request()
    result = await _satellites.get_satellites_overview(request)
    assert result["satellites"][0]["activity"] is None


async def test_registry_failure_and_missing_index_return_empty_overview():
    request, ha, _ = _request(registry_loaded=False)
    ha.get_entity_registry.side_effect = RuntimeError("ws down")
    request.app.state.entity_index = None
    result = await _satellites.get_satellites_overview(request)
    assert result == {"registry_loaded": False, "satellites": [], "unlinked_music_assistant_players": []}


async def test_without_entity_index_falls_back_to_device_area_and_registry_names():
    request, _, _ = _request()
    request.app.state.entity_index = None
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    assert device["area_id"] == "kitchen"
    assert device["assist_satellites"][0]["name"] == "Echo Kitchen"
    assert not [p for p in device["players"] if p["relation"] == "room"]


async def test_satellites_sorted_by_name_and_unknown_device_uses_id():
    rows = [
        *_registry_rows(),
        _row("assist_satellite.zed", "sat-z", "esphome", "dev9"),
        _row("assist_satellite.alpha", "sat-a", "esphome", "dev0"),
    ]
    request, _, _ = _request(rows=rows)
    result = await _satellites.get_satellites_overview(request)
    assert [(s["device_id"], s["name"]) for s in result["satellites"]] == [
        ("dev0", "dev0"),
        ("dev9", "dev9"),
        ("dev1", "Echo Show Kitchen"),
    ]


async def test_hidden_satellite_entity_creates_no_device():
    rows = [dict(r, hidden_by="user") if r["entity_id"] == SAT else r for r in _registry_rows()]
    request, _, _ = _request(rows=rows)
    assert (await _satellites.get_satellites_overview(request))["satellites"] == []


async def test_iso_utc_normalizes_stored_timestamps():
    assert _satellites._iso_utc("2026-12-19 10:15:00") == "2026-12-19T10:15:00Z"
    assert _satellites._iso_utc("2026-12-19T10:15:00.250") == "2026-12-19T10:15:00Z"
    assert _satellites._iso_utc("2026-12-19T11:15:00+01:00") == "2026-12-19T10:15:00Z"
    assert _satellites._iso_utc("garbage") is None
    assert _satellites._iso_utc(None) is None
