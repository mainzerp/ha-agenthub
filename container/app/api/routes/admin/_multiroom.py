"""Read-only Music Assistant diagnostics for the satellite overview."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.agents.music_executor import _FEATURE_GROUPING, _group_members

logger = logging.getLogger(__name__)


async def music_areas(ha_client: Any) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Use the same current area snapshot as the music agent, at most once per overview."""
    cached = getattr(ha_client, "cached_music_areas", None)
    if not callable(cached):
        return {}
    try:
        areas = cached()
        if areas is None:
            async with asyncio.timeout(2):
                await ha_client.get_area_registry()
            areas = cached()
        return areas if isinstance(areas, dict) else {}
    except Exception:
        logger.debug("Music area data unavailable for satellites overview", exc_info=True)
        return {}


def _transfer_status(state: str | None, role: str, queue: str | None, supported: bool | None) -> str:
    """Indicate a possible role in a transfer. The executor checks both players again."""
    if state == "unavailable":
        return "unavailable"
    if role == "member" or (role == "leader" and state != "playing"):
        return "grouped"
    if role == "unknown" and supported is not False:
        return "unknown"
    if state == "playing":
        return "source" if queue else "busy"
    if state in ("idle", "paused", "off", "standby"):
        return "destination"
    return "unknown"


def multiroom_status(
    player: dict[str, Any],
    snapshot: dict[str, Any],
    area: tuple[str, tuple[str, ...]] | None,
    visible_names: dict[str, str],
) -> dict[str, Any]:
    """Resolve peer names only from the indexed, visible Music Assistant players."""
    entity_id = player["entity_id"]
    visible = player["visible_to"].get("music-agent")
    result: dict[str, Any] = {
        "grouping_supported": None,
        "role": "unknown",
        "leader": None,
        "members": None,
        "active_queue": None,
        "floor": None,
        "labels": None,
        "transfer": "hidden" if visible is False else "unknown",
    }
    if visible is not True or entity_id not in visible_names:
        return result
    if area is not None:
        floor, labels = area
        result.update(floor=floor or None, labels=list(labels))

    state = player["state"]
    attrs = snapshot.get("attributes")
    if state == "unavailable":
        result["transfer"] = "unavailable"
        return result
    if not isinstance(attrs, dict) or state not in ("playing", "idle", "paused", "off", "standby"):
        return result
    features = attrs.get("supported_features")
    if type(features) is int and features >= 0:
        result["grouping_supported"] = bool(features & _FEATURE_GROUPING)

    members = _group_members(snapshot) if result["grouping_supported"] else None
    if members is not None:
        if not members or members == [entity_id]:
            result.update(role="solo", members=[])
        elif (
            entity_id in members and len(set(members)) == len(members) and all(mid in visible_names for mid in members)
        ):
            result.update(
                role="leader" if members[0] == entity_id else "member",
                leader=visible_names[members[0]],
                members=[visible_names[mid] for mid in members],
            )
        else:
            # A partial membership list can misidentify the leader or expose a hidden peer's queue.
            return result
    elif attrs.get("group_members"):
        return result

    queue = attrs.get("active_queue")
    if isinstance(queue, str) and queue.strip():
        result["active_queue"] = queue.strip()
    result["transfer"] = _transfer_status(state, result["role"], result["active_queue"], result["grouping_supported"])
    return result
