"""Admin satellites overview and profile settings: devices, players, visibility, activity, profiles."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from app.api.routes.admin import _satellites
from app.db.repositories.satellite_profile import SatelliteProfileRepository, invalidate_satellite_profile_cache
from app.db.repositories.trace import TraceSummaryRepository
from app.entity import visibility
from app.ha_client.devices import DeviceDirectory, DeviceOrigin
from app.ha_client.websocket import parse_entity_registry_rows
from app.models.satellite_profile import SatelliteProfile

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
GROUPING = 524288
UNKNOWN_MULTIROOM = {
    "grouping_supported": None,
    "role": "unknown",
    "leader": None,
    "members": None,
    "active_queue": None,
    "floor": None,
    "labels": None,
    "transfer": "unknown",
}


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
        return_value={
            "dev1": {
                "last_at": "2026-12-19 10:15:00",
                "last_duration_ms": 1830,
                "turns": 42,
                "agenthub": {"samples": 40, "p50_ms": 820.25, "p95_ms": 1990.5},
            }
        }
    )
    monkeypatch.setattr(_satellites, "TraceSummaryRepository", repo)
    return repo


@pytest.fixture(autouse=True)
def profiles(monkeypatch):
    """Stored profiles by device_id, served by a fake repository (no database)."""
    stored: dict[str, SatelliteProfile] = {}
    repo = Mock()
    repo.list_all = AsyncMock(side_effect=lambda: dict(stored))
    monkeypatch.setattr(_satellites, "SatelliteProfileRepository", repo)
    return stored


@pytest.fixture
def stored_profiles(db_repository, monkeypatch):
    """Use the real repository against the temporary test database."""
    monkeypatch.setattr(_satellites, "SatelliteProfileRepository", SatelliteProfileRepository)
    return db_repository


def _client(request) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(_satellites.router, prefix="/api/admin")
    app.state.ha_client = request.app.state.ha_client
    app.state.entity_index = request.app.state.entity_index
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


async def test_speaker_results_only_for_visible_satellites_on_demand(activity):
    rows = [
        *_registry_rows(),
        _row("assist_satellite.second", "two", "esphome", "dev1"),
        _row("assist_satellite.bedroom", "three", "esphome", "dev2"),
        _row("assist_satellite.hidden", "four", "esphome", "dev3", hidden_by="user"),
    ]
    request, ha, _ = _request(rows=rows)
    counts = {"identified": 3, "unknown": 1, "too_short": 2, "timeout": 0, "other": 1}
    activity.speaker_results_by_device = AsyncMock(return_value={"dev1": counts, "dev3": counts})
    async with _client(request) as client:
        assert (await client.get("/api/admin/satellites")).status_code == 200
        activity.speaker_results_by_device.assert_not_awaited()
        ha.get_states.reset_mock()
        response = await client.get("/api/admin/satellites/speaker-results")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "window_days": 7,
        "devices": [{"device_id": "dev1", "counts": counts}, {"device_id": "dev2", "counts": None}],
    }
    activity.speaker_results_by_device.assert_awaited_once_with(["dev1", "dev2"], days=7)
    ha.get_states.assert_not_awaited()


@pytest.mark.parametrize("failure", ["registry", "database"])
async def test_speaker_results_failure_is_not_an_empty_report(activity, failure):
    request, ha, _ = _request()
    activity.speaker_results_by_device = AsyncMock(side_effect=RuntimeError("private database details"))
    if failure == "registry":
        ha.get_entity_registry.side_effect = RuntimeError("private registry details")
    async with _client(request) as client:
        response = await client.get("/api/admin/satellites/speaker-results")
    assert response.status_code == 503
    assert "private" not in response.text
    if failure == "registry":
        activity.speaker_results_by_device.assert_not_awaited()


async def test_no_ha_client_returns_empty_overview():
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    assert await _satellites.get_satellites_overview(request) == {
        "registry_loaded": False,
        "satellites": [],
        "unlinked_music_assistant_players": [],
        "media_players": [],
        "orphaned_profiles": [],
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
            "multiroom": {**UNKNOWN_MULTIROOM, "transfer": "unavailable"},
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
            "multiroom": UNKNOWN_MULTIROOM,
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
        "agenthub": {"samples": 40, "p50_ms": 820.25, "p95_ms": 1990.5},
    }
    ha.get_entity_registry.assert_awaited_once_with()
    ha.get_states.assert_awaited_once_with()
    index.list_entries_async.assert_awaited_once()
    activity.activity_by_device.assert_awaited_once_with(["dev1"], days=7)


def _ma_state(entity_id, state, members, *, queue=None, features=GROUPING):
    return {
        "entity_id": entity_id,
        "state": state,
        "attributes": {"supported_features": features, "group_members": members, "active_queue": queue},
    }


async def test_multiroom_uses_player_area_and_one_read_only_snapshot():
    entries = _entries()
    for entry in entries:
        if entry.entity_id == MA:
            entry.area = "living"
        elif entry.entity_id == ON_DEVICE_MA:
            entry.area = "kitchen"
    request, ha, _ = _request(
        entries=entries,
        states=[_ma_state(MA, "playing", [MA], queue="up1"), _ma_state(ON_DEVICE_MA, "idle", [])],
    )
    ha.get_area_registry = AsyncMock(return_value={"kitchen": "Kitchen", "living": "Living Room"})
    areas = {"living": ("Upstairs", ("East", "Quiet")), "kitchen": ("", ())}
    ha.cached_music_areas = Mock(side_effect=[None, areas])
    ha.call_service = AsyncMock()
    async with _client(request) as client:
        response = await client.get("/api/admin/satellites")
    assert response.status_code == 200
    device = response.json()["satellites"][0]
    assert device["area_id"] == "kitchen"
    players = {p["entity_id"]: p for p in device["players"]}
    assert players[MA]["multiroom"] == {
        "grouping_supported": True,
        "role": "solo",
        "leader": None,
        "members": [],
        "active_queue": "up1",
        "floor": "Upstairs",
        "labels": ["East", "Quiet"],
        "transfer": "source",
    }
    assert players[ON_DEVICE_MA]["multiroom"] == {
        **UNKNOWN_MULTIROOM,
        "grouping_supported": True,
        "role": "solo",
        "members": [],
        "labels": [],
        "transfer": "destination",
    }
    assert "multiroom" not in players[PLAYER] and "multiroom" not in players[SONOS]
    ha.get_states.assert_awaited_once_with()
    ha.get_area_registry.assert_awaited_once()
    ha.call_service.assert_not_awaited()


async def test_multiroom_shows_leader_first_on_both_players():
    entries = _entries()
    next(e for e in entries if e.entity_id == ON_DEVICE_MA).friendly_name = "Desk speaker"
    group = [MA, ON_DEVICE_MA]
    request, _, _ = _request(entries=entries, states=[_ma_state(eid, "playing", group, queue="up1") for eid in group])
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    diagnostics = {p["entity_id"]: p["multiroom"] for p in device["players"] if p["entity_id"] in group}
    assert diagnostics[MA]["role"] == "leader"
    assert diagnostics[MA]["transfer"] == "source"
    assert diagnostics[ON_DEVICE_MA]["role"] == "member"
    assert diagnostics[ON_DEVICE_MA]["transfer"] == "grouped"
    for info in diagnostics.values():
        assert info["leader"] == "Echo Kitchen"
        assert info["members"] == ["Echo Kitchen", "Desk speaker"]


@pytest.mark.parametrize("members", [None, "wrong type", [MA, MA], [ON_DEVICE_MA], [MA, "media_player.unknown"]])
async def test_multiroom_incomplete_membership_cannot_establish_a_solo_player(members):
    request, _, _ = _request(states=[_ma_state(MA, "idle", members)])
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    info = next(p["multiroom"] for p in device["players"] if p["entity_id"] == MA)
    assert info["grouping_supported"] is True
    assert info["role"] == "unknown" and info["leader"] is None and info["members"] is None
    assert info["transfer"] == "unknown"


async def test_multiroom_hidden_music_agent_peer_does_not_leak_into_membership(visible):
    visible.side_effect = lambda agent, eid, index, **kwargs: (agent, eid) != ("music-agent", ON_DEVICE_MA)
    group = [ON_DEVICE_MA, MA]
    request, _, _ = _request(states=[_ma_state(eid, "playing", group, queue="up1") for eid in group])
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    players = {p["entity_id"]: p for p in device["players"]}
    assert players[ON_DEVICE_MA]["multiroom"] == {**UNKNOWN_MULTIROOM, "transfer": "hidden"}
    assert players[MA]["multiroom"] == {**UNKNOWN_MULTIROOM, "grouping_supported": True}


async def test_multiroom_visibility_failure_hides_queue_and_area_metadata(visible):
    async def check(agent, eid, index, **kwargs):
        if agent == "music-agent" and eid == MA:
            raise RuntimeError("visibility unavailable")
        return True

    visible.side_effect = check
    entries = _entries()
    for entry in entries:
        if entry.entity_id in (MA, ON_DEVICE_MA):
            entry.area = "kitchen"
    request, ha, _ = _request(entries=entries, states=[_ma_state(MA, "playing", [], queue="private")])
    ha.get_area_registry = AsyncMock()
    ha.cached_music_areas = Mock(return_value={"kitchen": ("Ground", ("West",))})
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    players = {p["entity_id"]: p for p in device["players"]}
    assert players[MA]["multiroom"] == UNKNOWN_MULTIROOM
    assert players[ON_DEVICE_MA]["multiroom"]["floor"] == "Ground"
    ha.get_area_registry.assert_not_awaited()


@pytest.mark.parametrize("features", [-1, True, "524288", None])
async def test_multiroom_invalid_features_do_not_imply_solo_or_transfer_readiness(features):
    request, _, _ = _request(states=[_ma_state(MA, "idle", [], features=features)])
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    assert next(p["multiroom"] for p in device["players"] if p["entity_id"] == MA) == UNKNOWN_MULTIROOM


async def test_multiroom_playing_without_a_queue_cannot_supply_a_transfer():
    request, _, _ = _request(states=[_ma_state(MA, "playing", [], queue="  ")])
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    info = next(p["multiroom"] for p in device["players"] if p["entity_id"] == MA)
    assert info["active_queue"] is None and info["transfer"] == "busy"


async def test_multiroom_zero_features_and_area_lookup_failure_are_independent():
    entries = _entries()
    next(e for e in entries if e.entity_id == MA).area = "kitchen"
    request, ha, _ = _request(entries=entries, states=[_ma_state(MA, "idle", [], features=0)])
    ha.get_area_registry = AsyncMock(side_effect=OSError("area registry offline"))
    ha.cached_music_areas = Mock(return_value=None)
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    info = next(p["multiroom"] for p in device["players"] if p["entity_id"] == MA)
    assert info["grouping_supported"] is False
    assert info["floor"] is None and info["labels"] is None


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
    assert device["activity"] == {
        "last_at": None,
        "last_duration_ms": None,
        "turns": 0,
        "window_days": 7,
        "agenthub": {"samples": 0, "p50_ms": None, "p95_ms": None},
    }

    activity.activity_by_device.side_effect = RuntimeError("db locked")
    request, _, _ = _request()
    result = await _satellites.get_satellites_overview(request)
    assert result["satellites"][0]["activity"] is None


async def test_activity_exposes_duration_after_trace_flush(db_repository, monkeypatch):
    monkeypatch.setattr(_satellites, "TraceSummaryRepository", TraceSummaryRepository)
    await TraceSummaryRepository.create({"trace_id": "pending", "device_id": "dev1", "total_duration_ms": None})
    request, _, _ = _request()
    async with _client(request) as client:
        pending = await client.get("/api/admin/satellites")
        await TraceSummaryRepository.update_duration("pending", 0.0)
        completed = await client.get("/api/admin/satellites")

    assert pending.status_code == completed.status_code == 200
    before = pending.json()["satellites"][0]["activity"]
    after = completed.json()["satellites"][0]["activity"]
    assert before["turns"] == after["turns"] == 1
    assert before["last_at"] == after["last_at"]
    assert before["last_duration_ms"] is None
    assert before["agenthub"] == {"samples": 0, "p50_ms": None, "p95_ms": None}
    assert after["last_duration_ms"] == 0.0
    assert after["agenthub"] == {"samples": 1, "p50_ms": 0.0, "p95_ms": 0.0}


PIPELINES = "/api/admin/satellites/pipelines"
TIMINGS = "/api/admin/satellites/pipeline-timings"
PIPELINE = "voice-pipeline"
LIST_RUNS = "assist_pipeline/pipeline_debug/list"
GET_RUN = "assist_pipeline/pipeline_debug/get"


def _debug_run(second, device_id="dev1", satellite_id=SAT):
    def event(kind, offset, **data):
        return {"type": kind, "timestamp": f"2026-12-19T10:15:{second + offset:02d}+00:00", "data": data}

    return {
        "events": [
            event("run-start", 0, pipeline=PIPELINE, satellite_id=satellite_id, tts_output={"token": "private-token"}),
            event("stt-start", 0),
            event("stt-end", 1, stt_output={"text": "private-transcript"}),
            event("intent-start", 1, device_id=device_id, satellite_id=satellite_id, intent_input="private-transcript"),
            event("intent-end", 3),
            event("tts-start", 3, tts_input="private-speech"),
            event("tts-end", 6),
            event("run-end", 6),
        ]
    }


def _debug_commands(runs):
    async def command(msg_type, *, pipeline_id, pipeline_run_id=None):
        assert pipeline_id == PIPELINE
        if msg_type == LIST_RUNS:
            return {
                "pipeline_runs": [
                    {"pipeline_run_id": key, "timestamp": f"2026-12-19T10:15:{i:02d}+00:00"}
                    for i, key in enumerate(runs)
                ]
            }
        assert msg_type == GET_RUN
        return runs[pipeline_run_id]

    return AsyncMock(side_effect=command)


async def test_pipeline_picker_only_fetches_names_and_ids_on_demand():
    request, ha, _ = _request()
    pipeline = {"id": PIPELINE, "name": "Kitchen"}
    ha.send_ws_command = AsyncMock(
        return_value={"pipelines": [{**pipeline, "conversation_engine": "private"}], "preferred_pipeline": PIPELINE}
    )
    async with _client(request) as client:
        assert (await client.get("/api/admin/satellites")).status_code == 200
        ha.send_ws_command.assert_not_called()
        response = await client.get(PIPELINES)

    assert response.status_code == 200
    assert response.json() == {"pipelines": [pipeline], "preferred_pipeline": PIPELINE}
    ha.send_ws_command.assert_awaited_once_with("assist_pipeline/pipeline/list")


async def test_pipeline_timings_keep_concurrent_visible_satellites_and_no_content():
    second = "assist_satellite.den"
    hidden = "assist_satellite.hidden"
    rows = [
        *_registry_rows(),
        _row(second, "sat-2", "esphome", "dev2"),
        _row(hidden, "sat-3", "esphome", "dev3", hidden_by="user"),
    ]
    request, ha, _ = _request(rows=rows)
    runs = {
        "first": _debug_run(0),
        "second": _debug_run(1, "dev2", second),
        "hidden": _debug_run(2, "dev3", hidden),
        "missing": _debug_run(3, "unknown", "assist_satellite.missing"),
    }
    events = runs["first"]["events"]
    events.insert(2, {"type": "stt-vad-end", "timestamp": "2026-12-19T10:15:00.750Z", "data": {"timestamp": 500}})
    events.insert(
        5,
        {
            "type": "intent-progress",
            "timestamp": "2026-12-19T10:15:01.500Z",
            "data": {"tts_start_streaming": True, "chat_log_delta": {"content": "private-text"}},
        },
    )
    ha.send_ws_command = _debug_commands(runs)
    async with _client(request) as client:
        response = await client.get(TIMINGS, params={"pipeline_id": PIPELINE})

    assert response.status_code == 200
    assert "private-" not in response.text
    body = response.json()
    assert set(body) == {"runs", "partial"}
    assert body["partial"] is False
    assert [r["device_id"] for r in body["runs"]] == ["dev2", "dev1"]
    for run, second in zip(body["runs"], [1, 0], strict=True):
        assert datetime.fromisoformat(run.pop("started_at")) == datetime(2026, 12, 19, 10, 15, second, tzinfo=UTC)
        expected = (250, 750, 5250) if run["device_id"] == "dev1" else (None, None, None)
        assert (run.pop("vad_to_stt_ms"), run.pop("vad_to_stream_ms"), run.pop("vad_to_tts_end_ms")) == expected
        assert set(run) == {"device_id", "stt_ms", "intent_ms", "tts_ms"}
        assert (run["stt_ms"], run["intent_ms"], run["tts_ms"]) == (1000, 2000, 3000)
    assert ha.send_ws_command.await_args_list[0] == call(LIST_RUNS, pipeline_id=PIPELINE)
    assert ha.send_ws_command.await_count == 1 + len(runs)
    for run_id in runs:
        ha.send_ws_command.assert_any_await(GET_RUN, pipeline_id=PIPELINE, pipeline_run_id=run_id)


async def test_pipeline_timings_fetch_only_the_ten_newest_runs():
    request, ha, _ = _request()
    ha.send_ws_command = _debug_commands({f"run-{i}": _debug_run(i) for i in range(12)})
    async with _client(request) as client:
        response = await client.get(TIMINGS, params={"pipeline_id": PIPELINE})

    assert response.status_code == 200
    seconds = [datetime.fromisoformat(run["started_at"]).second for run in response.json()["runs"]]
    assert seconds == list(range(11, 1, -1))
    assert ha.send_ws_command.await_count == 11


async def test_pipeline_timings_distinguish_empty_partial_and_failed_history():
    request, ha, _ = _request()
    async with _client(request) as client:
        ha.send_ws_command = _debug_commands({})
        empty = await client.get(TIMINGS, params={"pipeline_id": PIPELINE})
        assert empty.status_code == 200
        assert empty.json() == {"runs": [], "partial": False}

        ha.send_ws_command = _debug_commands({"ok": _debug_run(0), "expired": None})
        partial = await client.get(TIMINGS, params={"pipeline_id": PIPELINE})
        assert partial.status_code == 200
        assert partial.json()["partial"] is True
        assert [r["device_id"] for r in partial.json()["runs"]] == ["dev1"]

        ha.send_ws_command = _debug_commands({"expired": None})
        failed = await client.get(TIMINGS, params={"pipeline_id": PIPELINE})
        assert failed.status_code == 503


@pytest.mark.parametrize("params", [{}, {"pipeline_id": ""}, {"pipeline_id": "a" * 129}])
async def test_pipeline_timings_reject_invalid_pipeline_id_before_ha_call(params):
    request, ha, _ = _request()
    ha.send_ws_command = AsyncMock()
    async with _client(request) as client:
        assert (await client.get(TIMINGS, params=params)).status_code == 422
    ha.send_ws_command.assert_not_called()


@pytest.mark.parametrize("path", [PIPELINES, TIMINGS])
@pytest.mark.parametrize("failure", ["missing client", "unsupported", "timeout"])
async def test_pipeline_diagnostics_unavailable(path, failure, monkeypatch):
    request, ha, _ = _request()
    ha.send_ws_command = AsyncMock(return_value=None)
    if failure == "missing client":
        request.app.state.ha_client = None
    elif failure == "timeout":
        monkeypatch.setattr(_satellites, "_PIPELINE_TIMEOUT_S", 0.05)

        async def stalled(*args, **kwargs):
            await asyncio.Event().wait()

        ha.send_ws_command.side_effect = stalled

    async with _client(request) as client, asyncio.timeout(2):
        response = await client.get(path, params={"pipeline_id": PIPELINE})
    assert response.status_code == 503


async def test_pipeline_timings_fail_closed_without_visible_registry():
    request, ha, _ = _request(registry_loaded=False)
    ha.get_entity_registry.side_effect = RuntimeError("registry unavailable")
    ha.send_ws_command = _debug_commands({"ok": _debug_run(0)})
    async with _client(request) as client:
        response = await client.get(TIMINGS, params={"pipeline_id": PIPELINE})
    assert response.status_code == 503
    assert "private-" not in response.text


async def test_registry_failure_and_missing_index_return_empty_overview():
    request, ha, _ = _request(registry_loaded=False)
    ha.get_entity_registry.side_effect = RuntimeError("ws down")
    request.app.state.entity_index = None
    result = await _satellites.get_satellites_overview(request)
    assert result == {
        "registry_loaded": False,
        "satellites": [],
        "unlinked_music_assistant_players": [],
        "media_players": [],
        "orphaned_profiles": [],
    }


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


async def test_overview_includes_profile_media_players_and_orphaned_profiles(profiles):
    profiles["dev1"] = SatelliteProfile(preferred_player=SONOS)
    profiles["gone"] = SatelliteProfile(preferred_player=MA)
    request, _, _ = _request()
    result = await _satellites.get_satellites_overview(request)

    assert result["satellites"][0]["profile"] == {"preferred_player": SONOS, "linked_player": None}
    assert result["orphaned_profiles"] == [
        {"device_id": "gone", "profile": {"preferred_player": MA, "linked_player": None}}
    ]
    players = result["media_players"]
    # Area name first (None last), then name; the area falls back to the device's area.
    assert [p["entity_id"] for p in players] == [PLAYER, SONOS, ON_DEVICE_MA, UNLINKED, OTHER_ROOM, MA]
    assert players[0] == {
        "entity_id": PLAYER,
        "name": "Echo Kitchen",
        "area_name": "Kitchen",
        "platform": "esphome",
        "available": True,
        "visible_to": BOTH,
    }
    assert players[2]["area_name"] == "Kitchen"
    assert players[3]["area_name"] == "Living Room"
    assert (players[5]["area_name"], players[5]["platform"], players[5]["available"]) == (
        None,
        "music_assistant",
        True,
    )
    assert players[4]["available"] is None


async def test_profile_defaults_and_orphans_need_a_loaded_registry(profiles):
    profiles["gone"] = SatelliteProfile(preferred_player=MA)
    request, _, _ = _request(registry_loaded=False)
    result = await _satellites.get_satellites_overview(request)
    assert result["satellites"][0]["profile"] == {"preferred_player": None, "linked_player": None}
    assert result["orphaned_profiles"] == []

    request, ha, _ = _request()
    ha.get_entity_registry.side_effect = RuntimeError("ws down")
    assert (await _satellites.get_satellites_overview(request))["orphaned_profiles"] == []


async def test_profile_repository_failure_degrades_to_empty_profiles(monkeypatch):
    repo = Mock()
    repo.list_all = AsyncMock(side_effect=RuntimeError("db locked"))
    monkeypatch.setattr(_satellites, "SatelliteProfileRepository", repo)
    request, _, _ = _request()
    result = await _satellites.get_satellites_overview(request)
    assert result["satellites"][0]["profile"] == {"preferred_player": None, "linked_player": None}
    assert result["orphaned_profiles"] == []


async def test_media_player_visibility_is_reported_per_agent(visible):
    async def check(agent_id, entity_id, index, **kwargs):
        return not (entity_id == OTHER_ROOM and agent_id == "music-agent")

    visible.side_effect = check
    request, _, _ = _request()
    players = (await _satellites.get_satellites_overview(request))["media_players"]
    other = next(p for p in players if p["entity_id"] == OTHER_ROOM)
    assert other["visible_to"] == {"media-agent": True, "music-agent": False}


async def test_put_profile_saves_and_overview_reads_it(stored_profiles):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/dev1/profile", json={"preferred_player": SONOS})
    assert response.status_code == 200
    assert response.json() == {"device_id": "dev1", "profile": {"preferred_player": SONOS, "linked_player": None}}
    assert (await SatelliteProfileRepository.get("dev1")).preferred_player == SONOS
    overview = await _satellites.get_satellites_overview(request)
    assert overview["satellites"][0]["profile"] == {"preferred_player": SONOS, "linked_player": None}
    assert overview["orphaned_profiles"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"preferred_player": SONOS, "volume": 3},
        {"preferred_player": "light.kitchen"},
        {"preferred_player": "media_player.Kitchen"},
    ],
)
async def test_put_profile_rejects_unknown_keys_and_invalid_ids(profiles, body):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/dev1/profile", json=body)
    assert response.status_code == 422


@pytest.mark.parametrize("device_id", ["dev.1", "dev%201", "x" * 65])
async def test_put_profile_rejects_bad_device_id(profiles, device_id):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put(f"/api/admin/satellites/{device_id}/profile", json={"preferred_player": SONOS})
    assert response.status_code == 422


async def test_put_profile_rejects_player_missing_from_index(profiles):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put(
            "/api/admin/satellites/dev1/profile", json={"preferred_player": "media_player.gone"}
        )
    assert response.status_code == 400
    assert "media_player.gone" in response.json()["detail"]
    _satellites.SatelliteProfileRepository.save.assert_not_called()


async def test_native_timer_snapshot_only_on_explicit_request(monkeypatch):
    request, ha, index = _request()
    snapshot = {"device_id": "dev1", "timers": [{"name": "Tea", "status": "paused", "remaining": 30}]}
    read = AsyncMock(return_value=snapshot)
    monkeypatch.setattr(_satellites, "native_timer_diagnostics", read)
    async with _client(request) as client:
        assert (await client.get("/api/admin/satellites")).status_code == 200
        read.assert_not_awaited()
        for _ in range(2):
            response = await client.get("/api/admin/satellites/timers", params={"device_id": "dev1"})
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.json() == snapshot
    assert read.await_args_list == [call(ha, index, "dev1")] * 2


@pytest.mark.parametrize("params", [{}, {"device_id": ""}, {"device_id": "a/b"}, {"device_id": "a" * 65}])
async def test_native_timer_snapshot_rejects_invalid_device_before_lookup(monkeypatch, params):
    request, _, _ = _request()
    read = AsyncMock()
    monkeypatch.setattr(_satellites, "native_timer_diagnostics", read)
    async with _client(request) as client:
        response = await client.get("/api/admin/satellites/timers", params=params)
    assert response.status_code == 422
    read.assert_not_awaited()


async def test_native_timer_snapshot_rejects_invisible_device_and_sanitizes_ha_failure(monkeypatch):
    request, _, _ = _request()
    read = AsyncMock(side_effect=[None, RuntimeError("private timer name")])
    monkeypatch.setattr(_satellites, "native_timer_diagnostics", read)
    async with _client(request) as client:
        for status in (404, 503):
            response = await client.get("/api/admin/satellites/timers?device_id=dev1")
            assert response.status_code == status
            assert "private timer name" not in response.text


async def test_native_timer_snapshot_bounds_slow_reads(monkeypatch):
    request, _, _ = _request()

    async def blocked(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(_satellites, "native_timer_diagnostics", blocked)
    monkeypatch.setattr(_satellites, "_TIMER_DIAGNOSTICS_TIMEOUT_S", 0.01)
    async with _client(request) as client:
        response = await client.get("/api/admin/satellites/timers?device_id=dev1")
    assert response.status_code == 503


_PROFILE_URL = "/api/admin/satellites/dev1/profile"
_RING_SENSOR = "binary_sensor.timer_alert"
_DESTINATION = "assist_satellite.hall"


@pytest.fixture
def escalation(monkeypatch, stored_profiles):
    rules = visibility._VisibilityRules(domain_include={"assist_satellite"}, entity_include={_RING_SENSOR})
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    rows = [
        *_registry_rows(),
        _row(_RING_SENSOR, "AA:BB:CC:DD:EE:FF/0/binary_sensor/Timer ringing", "esphome", "dev1"),
        _row(_DESTINATION, "hall-assist", "esphome", "dev2"),
    ]
    entries = [
        *_entries(),
        SimpleNamespace(entity_id=_RING_SENSOR, friendly_name="Timer ringing", area="kitchen"),
        SimpleNamespace(entity_id=_DESTINATION, friendly_name="Hall", area="hall"),
    ]
    request, ha, index = _request(rows=rows, entries=entries)
    index.get_by_id = Mock(side_effect=AssertionError)
    ha.get_state = AsyncMock(
        return_value={"entity_id": _DESTINATION, "state": "idle", "attributes": {"supported_features": 1}}
    )
    ha.call_service = AsyncMock()
    return SimpleNamespace(request=request, ha=ha, rows=rows, rules=rules)


async def test_escalation_is_opt_in_persisted_and_clearable_when_offline(escalation):
    payload = {"preferred_player": SONOS, "timer_escalation": {"target_device_id": "dev2"}}
    async with _client(escalation.request) as client:
        response = await client.put(_PROFILE_URL, json=payload)
        assert response.status_code == 200
        saved = response.json()["profile"]
        assert saved["timer_escalation"] == {"target_device_id": "dev2", "delay_seconds": 30}
        escalation.ha.get_state.assert_awaited_once_with(_DESTINATION)
        invalidate_satellite_profile_cache()
        overview = (await client.get("/api/admin/satellites")).json()
        by_device = {sat["device_id"]: sat["profile"] for sat in overview["satellites"]}
        assert by_device["dev1"] == saved
        assert "timer_escalation" not in by_device["dev2"]
        escalation.ha.get_state.side_effect = TimeoutError
        saved["preferred_player"] = PLAYER
        assert (await client.put(_PROFILE_URL, json=saved)).status_code == 200
        saved["timer_escalation"]["delay_seconds"] = 60
        assert (await client.put(_PROFILE_URL, json=saved)).status_code == 503
        assert (await SatelliteProfileRepository.get("dev1")).timer_escalation.delay_seconds == 30
        escalation.ha.get_entity_registry.side_effect = TimeoutError
        saved["timer_escalation"] = None
        assert (await client.put(_PROFILE_URL, json=saved)).status_code == 200
    invalidate_satellite_profile_cache()
    assert await SatelliteProfileRepository.get("dev1") == SatelliteProfile(preferred_player=PLAYER)
    escalation.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("seconds", [5, 600])
async def test_escalation_only_profile_survives_without_player_then_clears(escalation, seconds):
    setting = {"target_device_id": "dev2", "delay_seconds": seconds}
    async with _client(escalation.request) as client:
        response = await client.put(_PROFILE_URL, json={"timer_escalation": setting})
        assert response.status_code == 200 and response.json()["profile"]["timer_escalation"] == setting
        assert not (await SatelliteProfileRepository.get("dev1")).is_empty()
        escalation.ha.get_entity_registry.side_effect = TimeoutError
        assert (await client.put(_PROFILE_URL, json={})).status_code == 200
    assert "dev1" not in await SatelliteProfileRepository.list_all()


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"target_device_id": "a/b"},
        {"target_device_id": "a" * 65},
        {"target_device_id": "dev2", "unexpected": True},
        *({"target_device_id": "dev2", "delay_seconds": delay} for delay in (4, 601, True, 30.5, "30")),
    ],
)
async def test_invalid_timer_escalation_rejected_before_save(invalid):
    request, ha, _ = _request()
    async with _client(request) as client:
        assert (await client.put(_PROFILE_URL, json={"timer_escalation": invalid})).status_code == 422
    ha.get_entity_registry.assert_not_awaited()
    _satellites.SatelliteProfileRepository.save.assert_not_called()


@pytest.mark.parametrize(
    ("case", "status"),
    [
        ("self", 400),
        ("player", 400),
        ("ambiguous", 400),
        ("denied_sensor", 400),
        ("denied_source", 400),
        ("denied_target", 400),
        ("stale", 400),
        ("unsupported", 400),
        ("offline", 503),
        ("no_features", 503),
        ("wrong_state", 503),
        ("cold", 503),
    ],
)
async def test_timer_escalation_requires_trusted_visible_devices_and_target_capability(escalation, case, status):
    ha = escalation.ha
    target = {"self": "dev1", "player": "sonos1"}.get(case, "dev2")
    if case == "ambiguous":
        extra = _row("assist_satellite.second", "second", "esphome", "dev2")
        ha.get_entity_registry.return_value = parse_entity_registry_rows([*escalation.rows, extra])
    elif case == "denied_sensor":
        escalation.rules.entity_include.clear()
    elif case in {"denied_source", "denied_target"}:
        escalation.rules.domain_include = {"media_player"}
        escalation.rules.entity_include.add(SAT if case == "denied_target" else _DESTINATION)
    elif case == "stale":
        ha.cached_entities_for_device = Mock(return_value=None)
    elif case == "unsupported":
        ha.get_state.return_value["attributes"]["supported_features"] = 2
    elif case == "offline":
        ha.get_state.return_value["state"] = "unavailable"
    elif case == "no_features":
        ha.get_state.return_value["attributes"] = {}
    elif case == "wrong_state":
        ha.get_state.return_value["entity_id"] = SAT
    elif case == "cold":
        ha.hidden_entity_ids_loaded = False
    async with _client(escalation.request) as client:
        response = await client.put(_PROFILE_URL, json={"timer_escalation": {"target_device_id": target}})
    assert response.status_code == status
    assert _RING_SENSOR not in response.text and _DESTINATION not in response.text
    assert "dev1" not in await SatelliteProfileRepository.list_all()
    ha.call_service.assert_not_awaited()


async def test_put_profile_without_entity_index_is_unavailable(profiles):
    request, _, _ = _request()
    request.app.state.entity_index = None
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/dev1/profile", json={"preferred_player": SONOS})
    assert response.status_code == 503


async def test_put_profile_on_non_satellite_device_is_not_found(profiles):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/sonos1/profile", json={"preferred_player": SONOS})
    assert response.status_code == 404
    _satellites.SatelliteProfileRepository.save.assert_not_called()


async def test_put_profile_skips_device_check_until_registry_loaded(stored_profiles):
    request, _, _ = _request(registry_loaded=False)
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/sonos1/profile", json={"preferred_player": SONOS})
    assert response.status_code == 200
    assert (await SatelliteProfileRepository.get("sonos1")).preferred_player == SONOS


async def test_clearing_an_orphaned_profile_deletes_the_row(stored_profiles):
    await SatelliteProfileRepository.save("gone", SatelliteProfile(preferred_player=MA))
    request, _, _ = _request()
    assert (await _satellites.get_satellites_overview(request))["orphaned_profiles"] == [
        {"device_id": "gone", "profile": {"preferred_player": MA, "linked_player": None}}
    ]
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/gone/profile", json={"preferred_player": None})
    assert response.status_code == 200
    assert response.json() == {"device_id": "gone", "profile": {"preferred_player": None, "linked_player": None}}
    async with aiosqlite.connect(str(stored_profiles)) as db:
        cursor = await db.execute("SELECT COUNT(*) FROM satellite_profiles")
        assert (await cursor.fetchone())[0] == 0
    assert (await _satellites.get_satellites_overview(request))["orphaned_profiles"] == []


def _player_relations(device):
    return [(p["entity_id"], p["relation"], p["source_entity_id"]) for p in device["players"]]


async def test_linked_player_becomes_a_linked_row_and_leaves_the_unlinked_list(profiles):
    profiles["dev1"] = SatelliteProfile(linked_player=UNLINKED)
    request, _, _ = _request()
    result = await _satellites.get_satellites_overview(request)
    # Two own players on the device: no unambiguous source.
    assert _player_relations(result["satellites"][0]) == [
        (PLAYER, "device", None),
        (ON_DEVICE_MA, "device", None),
        (UNLINKED, "linked", None),
        (MA, "music_assistant", PLAYER),
        (SONOS, "room", None),
    ]
    assert result["unlinked_music_assistant_players"] == []
    assert result["satellites"][0]["profile"] == {"preferred_player": None, "linked_player": UNLINKED}


async def test_linked_player_source_is_the_single_own_player(profiles):
    profiles["dev1"] = SatelliteProfile(linked_player=UNLINKED)
    rows = [r for r in _registry_rows() if r["entity_id"] != ON_DEVICE_MA]
    request, _, _ = _request(rows=rows)
    device = (await _satellites.get_satellites_overview(request))["satellites"][0]
    assert (UNLINKED, "linked", PLAYER) in _player_relations(device)


async def test_linked_player_replaces_room_relation_but_never_device(profiles):
    profiles["dev1"] = SatelliteProfile(linked_player=SONOS)
    request, _, _ = _request()
    relations = _player_relations((await _satellites.get_satellites_overview(request))["satellites"][0])
    assert (SONOS, "linked", None) in relations
    assert all(not (eid == SONOS and rel == "room") for eid, rel, _ in relations)

    profiles["dev1"] = SatelliteProfile(linked_player=PLAYER)
    request, _, _ = _request()
    relations = _player_relations((await _satellites.get_satellites_overview(request))["satellites"][0])
    assert (PLAYER, "device", None) in relations
    assert all(rel != "linked" for _, rel, _ in relations)


async def test_hidden_or_unindexed_linked_player_is_not_listed(profiles):
    profiles["dev1"] = SatelliteProfile(linked_player=UNLINKED)
    rows = [dict(r, hidden_by="user") if r["entity_id"] == UNLINKED else r for r in _registry_rows()]
    request, _, _ = _request(rows=rows)
    relations = _player_relations((await _satellites.get_satellites_overview(request))["satellites"][0])
    assert all(rel != "linked" for _, rel, _ in relations)

    profiles["dev1"] = SatelliteProfile(linked_player="media_player.not_indexed")
    request, _, _ = _request()
    relations = _player_relations((await _satellites.get_satellites_overview(request))["satellites"][0])
    assert all(rel != "linked" for _, rel, _ in relations)


@pytest.mark.parametrize(
    ("linked", "detail"),
    [(PLAYER, "already a player of this device"), ("media_player.gone", "not an indexed media_player")],
)
async def test_put_profile_rejects_own_or_unknown_linked_player(profiles, linked, detail):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/dev1/profile", json={"linked_player": linked})
    assert response.status_code == 400
    assert detail in response.json()["detail"]
    _satellites.SatelliteProfileRepository.save.assert_not_called()


async def test_put_profile_replaces_the_full_profile(stored_profiles):
    request, _, _ = _request()
    async with _client(request) as client:
        response = await client.put(
            "/api/admin/satellites/dev1/profile", json={"preferred_player": SONOS, "linked_player": UNLINKED}
        )
        assert response.json()["profile"] == {"preferred_player": SONOS, "linked_player": UNLINKED}
        response = await client.put("/api/admin/satellites/dev1/profile", json={"linked_player": UNLINKED})
    assert response.status_code == 200
    assert response.json()["profile"] == {"preferred_player": None, "linked_player": UNLINKED}
    assert await SatelliteProfileRepository.get("dev1") == SatelliteProfile(linked_player=UNLINKED)


async def test_clearing_an_orphan_with_both_fields_deletes_the_row(stored_profiles):
    await SatelliteProfileRepository.save("gone", SatelliteProfile(preferred_player=MA, linked_player=UNLINKED))
    request, _, _ = _request()
    assert (await _satellites.get_satellites_overview(request))["orphaned_profiles"] == [
        {"device_id": "gone", "profile": {"preferred_player": MA, "linked_player": UNLINKED}}
    ]
    async with _client(request) as client:
        response = await client.put("/api/admin/satellites/gone/profile", json={})
    assert response.status_code == 200
    assert await SatelliteProfileRepository.list_all() == {}
