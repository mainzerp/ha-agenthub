"""Admin sub-router: Assist satellites with their rooms, players and recent activity.

Read-only and fail-soft: HA, entity-index or database failures degrade the
affected fields to ``null`` or empty lists instead of failing the request. The
relationships mirror ``app.agents.playback_defaults.satellite_playback_defaults``:
a player is on the listening device, a Music Assistant player linked to a
player of the listening device, or in the satellite's room.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request

from app.agents.satellite_targeting import satellite_status
from app.db.repository import TraceSummaryRepository
from app.entity.visibility import entity_is_visible
from app.ha_client.devices import get_device_directory
from app.ha_client.websocket import EntityRegistryInfo

logger = logging.getLogger(__name__)

router = APIRouter()

ACTIVITY_WINDOW_DAYS = 7
_TIMER_AGENT = "timer-agent"
_PLAYBACK_AGENTS = ("media-agent", "music-agent")
_RELATION_ORDER = {"device": 0, "music_assistant": 1, "room": 2}


def _empty_response(registry_loaded: bool = False) -> dict[str, Any]:
    return {"registry_loaded": registry_loaded, "satellites": [], "unlinked_music_assistant_players": []}


async def _load_registry(ha_client: Any) -> EntityRegistryInfo:
    try:
        registry = await ha_client.get_entity_registry()
    except Exception:
        logger.debug("Entity registry unavailable for satellites overview", exc_info=True)
        return EntityRegistryInfo()
    return registry if isinstance(registry, EntityRegistryInfo) else EntityRegistryInfo()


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
        return {"last_at": None, "last_duration_ms": None, "turns": 0, "window_days": ACTIVITY_WINDOW_DAYS}
    duration = row.get("last_duration_ms")
    turns = row.get("turns")
    return {
        "last_at": _iso_utc(row.get("last_at")),
        "last_duration_ms": float(duration) if isinstance(duration, (int, float)) else None,
        "turns": int(turns) if isinstance(turns, int) else 0,
        "window_days": ACTIVITY_WINDOW_DAYS,
    }


def _device_available(satellites: list[dict[str, Any]]) -> bool | None:
    flags = [row["available"] for row in satellites]
    if any(flag is True for flag in flags):
        return True
    if flags and all(flag is False for flag in flags):
        return False
    return None


@router.get("/satellites")
async def get_satellites_overview(request: Request):
    """List Assist satellites with room, availability, players, visibility and recent activity."""
    ha_client = getattr(request.app.state, "ha_client", None)
    if ha_client is None:
        return _empty_response()

    entity_index = getattr(request.app.state, "entity_index", None)
    registry = await _load_registry(ha_client)
    registry_loaded = bool(getattr(ha_client, "hidden_entity_ids_loaded", False))
    states = await _load_states(ha_client)
    directory = get_device_directory()

    satellite_ids = sorted(
        eid for eid in registry.device_ids if eid.startswith("assist_satellite.") and eid not in registry.hidden_ids
    )
    by_device: dict[str, list[str]] = {}
    for eid in satellite_ids:
        by_device.setdefault(registry.device_ids[eid], []).append(eid)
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
            }
        )
    satellites.sort(key=lambda row: (row["name"].casefold(), row["device_id"]))

    unlinked = await _unlinked_players(ha_client, registry, entries, set(by_device))
    return {"registry_loaded": registry_loaded, "satellites": satellites, "unlinked_music_assistant_players": unlinked}


async def _unlinked_players(
    ha_client: Any, registry: EntityRegistryInfo, entries: dict[str, Any], satellite_devices: set[str]
) -> list[dict[str, Any]]:
    """Music Assistant players the registry parse could not link, minus those on a satellite device."""
    issues = {
        eid: issue
        for eid, issue in registry.media_player_link_issues.items()
        if eid not in registry.hidden_ids and registry.device_ids.get(eid) not in satellite_devices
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
