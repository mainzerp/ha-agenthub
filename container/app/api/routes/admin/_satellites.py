"""Admin sub-router: Assist satellites with their rooms, players, settings and recent activity.

The overview is read-only and fail-soft: HA, entity-index or database failures
degrade the affected fields to ``null`` or empty lists instead of failing the
request. The relationships mirror
``app.agents.playback_defaults.satellite_playback_defaults``: a player is on the
listening device, a Music Assistant player linked to a player of the listening
device, or in the satellite's room. ``PUT /satellites/{device_id}/profile``
stores the per-satellite settings (``SatelliteProfile``) read by the voice path.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from pydantic import ConfigDict

from app.agents.satellite_targeting import satellite_status
from app.agents.timer_executor._diagnostics import native_timer_diagnostics
from app.agents.timer_executor._native_target import _targets
from app.api.routes.admin._multiroom import multiroom_status, music_areas
from app.db.repository import SatelliteProfileRepository, TraceSummaryRepository
from app.entity.visibility import entity_is_visible
from app.ha_client.devices import DeviceDirectory, get_device_directory
from app.ha_client.pipeline_timings import parse_pipeline_run
from app.ha_client.websocket import EntityRegistryInfo
from app.models.satellite_profile import DEVICE_ID_PATTERN, SatelliteProfile

logger = logging.getLogger(__name__)

router = APIRouter()

ACTIVITY_WINDOW_DAYS = 7
_PIPELINE_TIMEOUT_S = 8.0
_PIPELINE_RUN_LIMIT = 10
_PIPELINE_UNAVAILABLE = "Assist diagnostics unavailable. Check the Home Assistant connection and administrator access."
_TIMER_AGENT = "timer-agent"
_TIMER_DIAGNOSTICS_TIMEOUT_S = 8.0
_TIMER_UNAVAILABLE = "Native timer diagnostics unavailable. Check the Home Assistant connection and try again."
_PLAYBACK_AGENTS = ("media-agent", "music-agent")
_RELATION_ORDER = {"device": 0, "linked": 1, "music_assistant": 2, "room": 3}


class SatelliteProfileUpdate(SatelliteProfile):
    """Dashboard: the full profile of one satellite; unknown keys are rejected (422)."""

    model_config = ConfigDict(extra="forbid")


def _empty_response(registry_loaded: bool = False) -> dict[str, Any]:
    return {
        "registry_loaded": registry_loaded,
        "satellites": [],
        "unlinked_music_assistant_players": [],
        "media_players": [],
        "orphaned_profiles": [],
    }


def _profile_payload(profile: SatelliteProfile | None) -> dict[str, Any]:
    return (profile if profile is not None else SatelliteProfile()).model_dump(mode="json")


async def _load_registry(ha_client: Any) -> tuple[EntityRegistryInfo, bool]:
    """Return the entity registry and whether it was read (False: empty fallback)."""
    try:
        registry = await ha_client.get_entity_registry()
    except Exception:
        logger.debug("Entity registry unavailable for the satellites admin API", exc_info=True)
        return EntityRegistryInfo(), False
    if isinstance(registry, EntityRegistryInfo):
        return registry, True
    return EntityRegistryInfo(), False


async def _load_profiles() -> dict[str, SatelliteProfile] | None:
    """Return every stored satellite profile or None when the repository failed."""
    try:
        return await SatelliteProfileRepository.list_all()
    except Exception:
        logger.debug("Satellite profiles unavailable for satellites overview", exc_info=True)
        return None


async def _load_states(ha_client: Any) -> dict[str, dict[str, Any]] | None:
    """Return ``{entity_id: state}`` or None when HA states could not be read."""
    try:
        states = await ha_client.get_states()
    except Exception:
        logger.debug("HA states unavailable for satellites overview", exc_info=True)
        return None
    if not isinstance(states, list):
        return None
    return {
        entity_id: state
        for state in states
        if isinstance(state, dict) and isinstance(entity_id := state.get("entity_id"), str)
    }


async def _load_index_entries(entity_index: Any, entity_ids: list[str]) -> dict[str, Any]:
    """Read satellite and media player entries in one call and the listed ids one by one."""
    entries: dict[str, Any] = {}
    if entity_index is None:
        return entries
    try:
        for entry in await entity_index.list_entries_async(domains={"assist_satellite", "media_player"}):
            entity_id = getattr(entry, "entity_id", None)
            if isinstance(entity_id, str):
                entries[entity_id] = entry
    except Exception:
        logger.debug("Entity index listing failed for satellites overview", exc_info=True)
    for entity_id in entity_ids:
        if entity_id in entries:
            continue
        try:
            entry = await entity_index.get_by_id_async(entity_id)
        except Exception:
            logger.debug("Entity index lookup failed for %s", entity_id, exc_info=True)
            continue
        if entry is not None and getattr(entry, "entity_id", None) == entity_id:
            entries[entity_id] = entry
    return entries


def _entry_area(entry: Any) -> str | None:
    area = getattr(entry, "area", None)
    return area if isinstance(area, str) and area else None


def _entity_name(entity_id: str, entries: dict[str, Any], registry: EntityRegistryInfo) -> str:
    friendly = getattr(entries.get(entity_id), "friendly_name", None)
    if isinstance(friendly, str) and friendly.strip():
        return friendly
    own = registry.user_names.get(entity_id)
    if isinstance(own, str) and own.strip():
        return own
    return entity_id


def _state_value(states: dict[str, dict[str, Any]] | None, entity_id: str) -> str | None:
    if states is None:
        return None
    state = states.get(entity_id, {}).get("state")
    return state if isinstance(state, str) else None


def _player_available(states: dict[str, dict[str, Any]] | None, entity_id: str) -> bool | None:
    state = _state_value(states, entity_id)
    if state is None:
        return None
    return state != "unavailable"


async def _visible_to(agent_ids: tuple[str, ...], entity_id: str, entity_index: Any, **kwargs: Any) -> dict[str, Any]:
    result: dict[str, bool | None] = {}
    for agent_id in agent_ids:
        try:
            result[agent_id] = bool(await entity_is_visible(agent_id, entity_id, entity_index, **kwargs))
        except Exception:
            logger.debug("Visibility check failed for %s / %s", agent_id, entity_id, exc_info=True)
            result[agent_id] = None
    return result


def _iso_utc(value: Any) -> str | None:
    """Normalize a stored SQLite UTC timestamp to ``YYYY-MM-DDTHH:MM:SSZ``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


async def _load_activity(device_ids: list[str]) -> dict[str, dict[str, Any]] | None:
    """Return per-device activity rows or None when the trace query failed."""
    if not device_ids:
        return {}
    try:
        rows = await TraceSummaryRepository.activity_by_device(device_ids, days=ACTIVITY_WINDOW_DAYS)
    except Exception:
        logger.debug("Trace activity query failed for satellites overview", exc_info=True)
        return None
    return rows if isinstance(rows, dict) else None


def _activity_payload(rows: dict[str, dict[str, Any]] | None, device_id: str) -> dict[str, Any] | None:
    if rows is None:
        return None
    row = rows.get(device_id)
    if not isinstance(row, dict):
        row = {}
    duration = row.get("last_duration_ms")
    turns = row.get("turns")
    return {
        "last_at": _iso_utc(row.get("last_at")),
        "last_duration_ms": float(duration) if isinstance(duration, (int, float)) else None,
        "turns": int(turns) if isinstance(turns, int) else 0,
        "window_days": ACTIVITY_WINDOW_DAYS,
        "agenthub": row.get("agenthub") or {"samples": 0, "p50_ms": None, "p95_ms": None},
    }


def _device_available(satellites: list[dict[str, Any]]) -> bool | None:
    flags = [row["available"] for row in satellites]
    if any(flag is True for flag in flags):
        return True
    if flags and all(flag is False for flag in flags):
        return False
    return None


async def _pipeline_command(client: Any, command: str, **params: str) -> dict[str, Any]:
    """Keep raw debug responses and HA errors out of admin responses and logs."""
    try:
        result = await client.send_ws_command(command, **params)
    except Exception:
        raise HTTPException(503, _PIPELINE_UNAVAILABLE) from None
    if not isinstance(result, dict):
        raise HTTPException(503, _PIPELINE_UNAVAILABLE)
    return result


@router.get("/satellites/pipelines")
async def get_satellite_pipelines(request: Request):
    """Offer pipeline names only after the admin opens diagnostics."""
    client = getattr(request.app.state, "ha_client", None)
    try:
        async with asyncio.timeout(_PIPELINE_TIMEOUT_S):
            result = await _pipeline_command(client, "assist_pipeline/pipeline/list")
    except TimeoutError:
        raise HTTPException(503, _PIPELINE_UNAVAILABLE) from None
    if not isinstance(result.get("pipelines"), list):
        raise HTTPException(503, _PIPELINE_UNAVAILABLE)
    pipelines = []
    for item in result["pipelines"]:
        if isinstance(item, dict) and isinstance(pid := item.get("id"), str) and pid:
            name = item.get("name")
            pipelines.append({"id": pid, "name": name if isinstance(name, str) and name else pid})
    preferred = result.get("preferred_pipeline")
    if not any(item["id"] == preferred for item in pipelines):
        preferred = None
    return {"pipelines": pipelines, "preferred_pipeline": preferred}


async def _recent_pipeline_timings(client: Any, pipeline_id: str) -> dict[str, Any]:
    registry, loaded = await _load_registry(client)
    if not loaded:
        raise HTTPException(503, _PIPELINE_UNAVAILABLE)
    satellites = {
        eid: device_id
        for eid, device_id in registry.device_ids.items()
        if eid.startswith("assist_satellite.") and eid not in registry.hidden_ids and device_id
    }
    if not satellites:
        return {"runs": [], "partial": False}
    history = await _pipeline_command(client, "assist_pipeline/pipeline_debug/list", pipeline_id=pipeline_id)
    if not isinstance(history.get("pipeline_runs"), list):
        raise HTTPException(503, _PIPELINE_UNAVAILABLE)

    # HA keeps runs in insertion order. Bound both the sample and in-flight requests.
    run_ids = []
    for item in reversed(history["pipeline_runs"]):
        run_id = item.get("pipeline_run_id") if isinstance(item, dict) else None
        if isinstance(run_id, str) and run_id and run_id not in run_ids:
            run_ids.append(run_id)
            if len(run_ids) == _PIPELINE_RUN_LIMIT:
                break
    slots = asyncio.Semaphore(3)

    async def read_run(run_id: str) -> tuple[bool, dict[str, Any] | None]:
        async with slots:
            try:
                result = await _pipeline_command(
                    client, "assist_pipeline/pipeline_debug/get", pipeline_id=pipeline_id, pipeline_run_id=run_id
                )
            except HTTPException:
                return False, None
            events = result.get("events")
            if not isinstance(events, list):
                return False, None
            return True, parse_pipeline_run(events, satellites)

    results = await asyncio.gather(*(read_run(rid) for rid in run_ids))
    if results and not any(ok for ok, _ in results):
        raise HTTPException(503, _PIPELINE_UNAVAILABLE)
    runs = [run for _, run in results if run is not None]
    runs.sort(key=lambda run: run["started_at"], reverse=True)
    return {"runs": runs, "partial": any(not ok for ok, _ in results)}


@router.get("/satellites/pipeline-timings")
async def get_satellite_pipeline_timings(
    request: Request, pipeline_id: Annotated[str, Query(min_length=1, max_length=128)]
):
    """Read one pipeline on demand, independently of dashboard polling and voice turns."""
    client = getattr(request.app.state, "ha_client", None)
    try:
        async with asyncio.timeout(_PIPELINE_TIMEOUT_S):
            return await _recent_pipeline_timings(client, pipeline_id)
    except TimeoutError:
        raise HTTPException(503, _PIPELINE_UNAVAILABLE) from None


@router.get("/satellites/timers")
async def get_satellite_timers(
    request: Request, response: Response, device_id: Annotated[str, Query(pattern=DEVICE_ID_PATTERN)]
):
    """Fetch one fresh native timer snapshot only when requested by an admin."""
    client = getattr(request.app.state, "ha_client", None)
    index = getattr(request.app.state, "entity_index", None)
    if client is None or index is None:
        raise HTTPException(503, _TIMER_UNAVAILABLE)
    try:
        async with asyncio.timeout(_TIMER_DIAGNOSTICS_TIMEOUT_S):
            snapshot = await native_timer_diagnostics(client, index, device_id)
    except Exception:
        logger.debug("Native timer diagnostics failed", exc_info=True)
        raise HTTPException(503, _TIMER_UNAVAILABLE) from None
    if snapshot is None:
        raise HTTPException(404, "No unique satellite is visible to the timer agent for this device.")
    response.headers["Cache-Control"] = "no-store"
    return snapshot


def _satellites_by_device(registry: EntityRegistryInfo) -> dict[str, list[str]]:
    by_device: dict[str, list[str]] = {}
    for eid, device_id in sorted(registry.device_ids.items()):
        if eid.startswith("assist_satellite.") and eid not in registry.hidden_ids and device_id:
            by_device.setdefault(device_id, []).append(eid)
    return by_device


@router.get("/satellites/speaker-results")
async def get_satellite_speaker_results(request: Request, response: Response):
    """Compare recent speaker decisions without polling traces or reading recordings."""
    unavailable = "Speaker results unavailable. Check the device registry and try again."
    client = getattr(request.app.state, "ha_client", None)
    if client is None:
        raise HTTPException(503, unavailable)
    try:
        async with asyncio.timeout(8.0):
            registry, loaded = await _load_registry(client)
            if not loaded:
                raise HTTPException(503, unavailable)
            device_ids = sorted(_satellites_by_device(registry))
            counts = await TraceSummaryRepository.speaker_results_by_device(device_ids, days=ACTIVITY_WINDOW_DAYS)
    except HTTPException:
        raise
    except Exception:
        logger.debug("Speaker comparison failed", exc_info=True)
        raise HTTPException(503, unavailable) from None
    response.headers["Cache-Control"] = "no-store"
    return {
        "window_days": ACTIVITY_WINDOW_DAYS,
        "devices": [{"device_id": device_id, "counts": counts.get(device_id)} for device_id in device_ids],
    }


@router.get("/satellites")
async def get_satellites_overview(request: Request):
    """List Assist satellites with room, availability, players, visibility and recent activity."""
    ha_client = getattr(request.app.state, "ha_client", None)
    if ha_client is None:
        return _empty_response()

    entity_index = getattr(request.app.state, "entity_index", None)
    registry, registry_read = await _load_registry(ha_client)
    registry_loaded = bool(getattr(ha_client, "hidden_entity_ids_loaded", False))
    states = await _load_states(ha_client)
    directory = get_device_directory()
    profiles = await _load_profiles()

    by_device = _satellites_by_device(registry)
    players_by_device: dict[str, list[str]] = {}
    volumes_by_device: dict[str, list[str]] = {}
    for eid, device_id in sorted(registry.device_ids.items()):
        if eid in registry.hidden_ids:
            continue
        if eid.startswith("media_player."):
            players_by_device.setdefault(device_id, []).append(eid)
        elif eid.startswith("number.") and eid in registry.assistant_volume_ids:
            volumes_by_device.setdefault(device_id, []).append(eid)

    volume_ids = sorted(eid for rows in volumes_by_device.values() for eid in rows)
    entries = await _load_index_entries(entity_index, volume_ids)
    activity = await _load_activity(sorted(by_device))

    # Visible media players by index area, for the room relation.
    room_players: dict[str, list[str]] = {}
    for eid, entry in entries.items():
        area = _entry_area(entry)
        if area and eid.startswith("media_player.") and eid not in registry.hidden_ids:
            room_players.setdefault(area, []).append(eid)

    satellites: list[dict[str, Any]] = []
    for device_id, sat_ids in by_device.items():
        origin = directory.lookup(device_id)
        area_id = next((area for eid in sat_ids if (area := _entry_area(entries.get(eid)))), None)
        if area_id is None and origin is not None:
            area_id = origin.area_id

        assist_rows: list[dict[str, Any]] = []
        for eid in sat_ids:
            state = states.get(eid, {}) if states is not None else {}
            attrs = state.get("attributes")
            features = attrs.get("supported_features") if isinstance(attrs, dict) else None
            status = satellite_status(state.get("state"), features)
            assist_rows.append(
                {
                    "entity_id": eid,
                    "name": _entity_name(eid, entries, registry),
                    "state": _state_value(states, eid),
                    "available": status.available,
                    "supports_announce": status.supports_announce,
                    "supports_start_conversation": status.supports_start_conversation,
                    "visible_to": await _visible_to(
                        (_TIMER_AGENT,), eid, entity_index, fail_closed_on_metadata_gap=True
                    ),
                }
            )

        device_players = players_by_device.get(device_id, [])
        relations: dict[str, tuple[str, str | None]] = {eid: ("device", None) for eid in device_players}
        for eid, sources in registry.media_player_sources.items():
            if eid in relations or eid in registry.hidden_ids:
                continue
            source = next((s for s in sources if s in device_players and s not in registry.hidden_ids), None)
            if source is not None:
                relations[eid] = ("music_assistant", source)
        if area_id is not None:
            for eid in room_players.get(area_id, []):
                relations.setdefault(eid, ("room", None))
        # Manual link from the profile: replaces a Music Assistant or room relation, never "device".
        linked = (profiles or {}).get(device_id, SatelliteProfile()).linked_player
        if (
            linked is not None
            and linked in entries
            and linked not in registry.hidden_ids
            and relations.get(linked, ("", None))[0] != "device"
        ):
            relations[linked] = ("linked", device_players[0] if len(device_players) == 1 else None)

        player_rows: list[dict[str, Any]] = []
        for eid, (relation, source) in sorted(
            relations.items(), key=lambda item: (_RELATION_ORDER[item[1][0]], item[0])
        ):
            player_rows.append(
                {
                    "entity_id": eid,
                    "name": _entity_name(eid, entries, registry),
                    "platform": registry.platforms.get(eid),
                    "state": _state_value(states, eid),
                    "available": _player_available(states, eid),
                    "relation": relation,
                    "source_entity_id": source,
                    "visible_to": await _visible_to(_PLAYBACK_AGENTS, eid, entity_index),
                }
            )

        volume_rows = [
            {
                "entity_id": eid,
                "name": _entity_name(eid, entries, registry),
                "visible_to": await _visible_to(_PLAYBACK_AGENTS, eid, entity_index),
            }
            for eid in volumes_by_device.get(device_id, [])
        ]

        satellites.append(
            {
                "device_id": device_id,
                "name": (origin.name if origin is not None and origin.name else None) or device_id,
                "area_id": area_id,
                "area_name": directory.area_name(area_id),
                "available": _device_available(assist_rows),
                "assist_satellites": assist_rows,
                "players": player_rows,
                "assistant_volume": volume_rows,
                "activity": _activity_payload(activity, device_id),
                "profile": _profile_payload((profiles or {}).get(device_id)),
            }
        )
    satellites.sort(key=lambda row: (row["name"].casefold(), row["device_id"]))

    manually_linked = {
        linked
        for device_id in by_device
        if (linked := (profiles or {}).get(device_id, SatelliteProfile()).linked_player) is not None
    }
    unlinked = await _unlinked_players(ha_client, registry, entries, set(by_device), manually_linked)
    # Satellite membership is only trusted from a registry that was read and loaded.
    orphaned = (
        [
            {"device_id": device_id, "profile": _profile_payload(profile)}
            for device_id, profile in sorted(profiles.items())
            if device_id not in by_device
        ]
        if profiles and registry_loaded and registry_read
        else []
    )
    media_players = await _media_player_rows(entries, registry, states, directory, entity_index)
    await _add_multiroom_diagnostics(ha_client, satellites, media_players, registry, entries, states or {})
    return {
        "registry_loaded": registry_loaded,
        "satellites": satellites,
        "unlinked_music_assistant_players": unlinked,
        "media_players": media_players,
        "orphaned_profiles": orphaned,
    }


async def _add_multiroom_diagnostics(
    ha_client: Any,
    satellites: list[dict[str, Any]],
    media_players: list[dict[str, Any]],
    registry: EntityRegistryInfo,
    entries: dict[str, Any],
    states: dict[str, dict[str, Any]],
) -> None:
    """Share one area lookup and the overview's state and visibility snapshots across all cards."""
    players = [p for sat in satellites for p in sat["players"] if p["platform"] == "music_assistant"]
    if not players:
        return
    visible_names = {
        p["entity_id"]: p["name"]
        for p in media_players
        if p["platform"] == "music_assistant"
        and p["entity_id"] not in registry.hidden_ids
        and p["visible_to"].get("music-agent") is True
    }
    area_ids = {
        eid: area
        for player in players
        if (eid := player["entity_id"]) in visible_names and (area := _entry_area(entries.get(eid)))
    }
    areas = await music_areas(ha_client) if area_ids else {}
    for player in players:
        eid = player["entity_id"]
        area = areas.get(area_ids[eid]) if eid in area_ids else None
        player["multiroom"] = multiroom_status(player, states.get(eid, {}), area, visible_names)


async def _media_player_rows(
    entries: dict[str, Any],
    registry: EntityRegistryInfo,
    states: dict[str, dict[str, Any]] | None,
    directory: DeviceDirectory,
    entity_index: Any,
) -> list[dict[str, Any]]:
    """Every indexed media player, the choices for a satellite's preferred player."""
    rows: list[dict[str, Any]] = []
    for eid, entry in entries.items():
        if not eid.startswith("media_player."):
            continue
        origin = directory.lookup(registry.device_ids.get(eid))
        area_id = _entry_area(entry) or (origin.area_id if origin is not None else None)
        rows.append(
            {
                "entity_id": eid,
                "name": _entity_name(eid, entries, registry),
                "area_name": directory.area_name(area_id),
                "platform": registry.platforms.get(eid),
                "available": _player_available(states, eid),
                "visible_to": await _visible_to(_PLAYBACK_AGENTS, eid, entity_index),
            }
        )
    rows.sort(
        key=lambda row: (
            row["area_name"] is None,
            (row["area_name"] or "").casefold(),
            row["name"].casefold(),
            row["entity_id"],
        )
    )
    return rows


async def _trusted_registry(ha_client: Any) -> EntityRegistryInfo | None:
    """The entity registry when it is loaded and could be read now, else None (membership unknown)."""
    if ha_client is None or not bool(getattr(ha_client, "hidden_entity_ids_loaded", False)):
        return None
    registry, registry_read = await _load_registry(ha_client)
    return registry if registry_read else None


def _has_satellite(registry: EntityRegistryInfo, device_id: str) -> bool:
    return any(
        eid.startswith("assist_satellite.") and owner == device_id and eid not in registry.hidden_ids
        for eid, owner in registry.device_ids.items()
    )


async def _require_indexed_player(entity_index: Any, field: str, entity_id: str) -> None:
    if entity_index is None:
        raise HTTPException(status_code=503, detail=f"Entity index is not available; cannot validate {field}")
    try:
        entry = await entity_index.get_by_id_async(entity_id)
    except Exception:
        logger.debug("Entity index lookup failed for %s", entity_id, exc_info=True)
        raise HTTPException(status_code=503, detail=f"Entity index lookup failed; cannot validate {field}") from None
    if entry is None or getattr(entry, "entity_id", None) != entity_id:
        raise HTTPException(status_code=400, detail=f"{field} {entity_id} is not an indexed media_player")


async def _require_timer_escalation(ha_client: Any, entity_index: Any, source: str, target: str) -> None:
    """Check both device links using the same exact, visible controls as timer execution."""
    if source == target:
        raise HTTPException(400, "Choose another satellite for timer escalation.")
    if entity_index is None:
        raise HTTPException(503, _TIMER_UNAVAILABLE)
    try:
        async with asyncio.timeout(_TIMER_DIAGNOSTICS_TIMEOUT_S):
            if not await _targets(ha_client, entity_index, source, "binary_sensor"):
                raise HTTPException(400, "The timer agent needs one visible satellite and Timer ringing sensor here.")
            destination = await _targets(ha_client, entity_index, target)
            if not destination:
                raise HTTPException(400, "Select a unique destination satellite visible to the timer agent.")
            row = await ha_client.get_state(destination[0])
    except HTTPException:
        raise
    except Exception:
        logger.debug("Could not validate timer escalation", exc_info=True)
        raise HTTPException(503, _TIMER_UNAVAILABLE) from None
    if not isinstance(row, dict) or row.get("entity_id", destination[0]) != destination[0]:
        raise HTTPException(503, _TIMER_UNAVAILABLE)
    attrs = row.get("attributes")
    features = attrs.get("supported_features") if isinstance(attrs, dict) else None
    status = satellite_status(row.get("state"), features)
    if not status.available or status.supports_announce is None:
        raise HTTPException(503, "Cannot verify announcement support on the destination satellite.")
    if not status.supports_announce:
        raise HTTPException(400, "The destination satellite does not support announcements.")


@router.put("/satellites/{device_id}/profile")
async def put_satellite_profile(
    request: Request,
    payload: SatelliteProfileUpdate,
    device_id: Annotated[str, Path(pattern=DEVICE_ID_PATTERN)],
) -> dict[str, Any]:
    """Replace a satellite's full profile (a missing field means null); all-null deletes the stored row.

    A non-empty profile needs a device with an assist_satellite entity once the
    registry is loaded (404 otherwise); clearing is always allowed so profiles
    of removed devices can be deleted. ``linked_player`` may not be a player
    of the same device (it is linked by device membership already).
    """
    profile = SatelliteProfile.model_validate(payload.model_dump())
    if profile.is_empty():
        stored = await SatelliteProfileRepository.save(device_id, profile)
        logger.info("Satellite profile for device %s cleared", device_id)
        return {"device_id": device_id, "profile": _profile_payload(stored)}
    previous = None
    if "timer_escalation" in payload.model_fields_set:
        previous = await SatelliteProfileRepository.get(device_id)
        # Silencing future alerts must still work when an existing player or device is offline.
        if previous.timer_escalation is not None and profile == previous.model_copy(update={"timer_escalation": None}):
            stored = await SatelliteProfileRepository.save(device_id, profile)
            return {"device_id": device_id, "profile": _profile_payload(stored)}
    ha_client = getattr(request.app.state, "ha_client", None)
    registry = await _trusted_registry(ha_client)
    if registry is not None and not _has_satellite(registry, device_id):
        raise HTTPException(status_code=404, detail=f"Device {device_id} has no Assist satellite entity")
    entity_index = getattr(request.app.state, "entity_index", None)
    if profile.timer_escalation is not None and (
        previous is None or previous.timer_escalation != profile.timer_escalation
    ):
        if registry is None:
            raise HTTPException(503, _TIMER_UNAVAILABLE)
        await _require_timer_escalation(ha_client, entity_index, device_id, profile.timer_escalation.target_device_id)
    if profile.preferred_player is not None:
        await _require_indexed_player(entity_index, "preferred_player", profile.preferred_player)
    if profile.linked_player is not None:
        await _require_indexed_player(entity_index, "linked_player", profile.linked_player)
        if registry is not None and registry.device_ids.get(profile.linked_player) == device_id:
            raise HTTPException(
                status_code=400,
                detail=f"linked_player {profile.linked_player} is already a player of this device",
            )
    stored = await SatelliteProfileRepository.save(device_id, profile)
    logger.info("Satellite profile for device %s saved: %s", device_id, stored.model_dump_json(exclude_none=True))
    return {"device_id": device_id, "profile": _profile_payload(stored)}


async def _unlinked_players(
    ha_client: Any,
    registry: EntityRegistryInfo,
    entries: dict[str, Any],
    satellite_devices: set[str],
    manually_linked: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Music Assistant players the registry parse could not link.

    Excludes players on a satellite device and players a listed satellite's
    profile links manually (``linked_player``).
    """
    linked = manually_linked or set()
    issues = {
        eid: issue
        for eid, issue in registry.media_player_link_issues.items()
        if eid not in registry.hidden_ids
        and eid not in linked
        and registry.device_ids.get(eid) not in satellite_devices
    }
    if not issues:
        return []
    identities: dict[str, Any] = {}
    getter = getattr(ha_client, "get_media_player_identities", None)
    if callable(getter):
        try:
            result = await getter()
        except Exception:
            logger.debug("Media player identities unavailable for satellites overview", exc_info=True)
        else:
            identities = result if isinstance(result, dict) else {}
    directory = get_device_directory()
    rows: list[dict[str, Any]] = []
    for eid, issue in issues.items():
        device_id = registry.device_ids.get(eid)
        origin = directory.lookup(device_id)
        area_id = _entry_area(entries.get(eid)) or (origin.area_id if origin is not None else None)
        identity = identities.get(eid)
        identity = identity if isinstance(identity, dict) else {}
        manufacturer = identity.get("manufacturer")
        model = identity.get("model")
        rows.append(
            {
                "entity_id": eid,
                "name": _entity_name(eid, entries, registry),
                "player_id": issue.player_id,
                "reason": issue.reason,
                "candidates": list(issue.candidates),
                "device_id": device_id,
                "area_id": area_id,
                "area_name": directory.area_name(area_id),
                "manufacturer": manufacturer if isinstance(manufacturer, str) and manufacturer else None,
                "model": model if isinstance(model, str) and model else None,
            }
        )
    rows.sort(key=lambda row: (row["name"].casefold(), row["entity_id"]))
    return rows
