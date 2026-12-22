"""Read native and scheduled timers across an explicit set of visible satellites."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from typing import TYPE_CHECKING, Any

from . import _helpers, _native, _native_target, _reads

if TYPE_CHECKING:
    from ._destinations import TimerDestination

_LOGGER = logging.getLogger(__name__)
_READ_TIMEOUT_S = 2.5
_CONCURRENT_DEVICES = 3


async def _native_rows(client, index, destination: TimerDestination, slots: asyncio.Semaphore) -> list[dict] | None:
    """An absent list leaves only scheduler timers. An unreadable list leaves the result incomplete."""
    try:
        # Include queueing time so a slow household cannot multiply the voice budget.
        async with asyncio.timeout(_READ_TIMEOUT_S), slots:
            device = destination.device_id
            registry = await _native_target._device_registry(client, device)
            if registry is None or _native_target._candidates(registry, device, "assist_satellite") != [
                destination.entity_id
            ]:
                return None
            lists = _native_target._candidates(registry, device, "timer_list")
            if not lists:
                return []
            if len(lists) != 1 or not await _native_target._visible(index, lists[0]):
                return None
            async with asyncio.TaskGroup() as group:
                satellite = group.create_task(_native_target._state(client, destination.entity_id))
                timer_list = group.create_task(_native_target._state(client, lists[0]))
            if not satellite.result() or not timer_list.result():
                return None
            timers = await _native._current(client, lists[0])
            if timers is None:
                return None
            now = int(time.time())
            return [dict(_native._as_row(timer, now), origin_device_id=device) for timer in timers]
    except Exception:
        _LOGGER.debug("Could not read satellite timers", exc_info=True)
        return None


async def _scheduled_rows(devices: set[str]) -> list[dict] | None:
    scheduler = _helpers._get_scheduler()
    if scheduler is None:
        return None
    try:
        async with asyncio.timeout(_READ_TIMEOUT_S):
            rows = await scheduler.list(area=None, kinds=_helpers.TIMER_KINDS, states=_reads._LISTED_STATES)
            return [
                row
                for row in rows
                if row.get("origin_device_id") in devices
                and (row.get("kind") or "plain") in _helpers.TIMER_KINDS
                and row.get("state") in _reads._LISTED_STATES
            ]
    except Exception:
        _LOGGER.debug("Could not read scheduled timers", exc_info=True)
        return None


def _device_labels(destinations: list[TimerDestination]) -> dict[str, str]:
    labels = {}
    for target in destinations:
        room = target.area_name or (target.area_id or "").replace("_", " ")
        name = target.name or target.entity_id.partition(".")[2].replace("_", " ")
        labels[target.device_id] = f"{room}, {name}" if room and room.casefold() not in name.casefold() else name
    counts = Counter(label.casefold() for label in labels.values())
    for target in destinations:
        label = labels[target.device_id]
        if counts[label.casefold()] > 1:
            suffix = target.entity_id.partition(".")[2].replace("_", " ")
            labels[target.device_id] = f"{label} ({suffix})"
    return labels


def _matching_rows(rows: list[dict], operation: str, name: str, selector: int | None) -> list[dict]:
    """Apply exact-name precedence across all selected devices and both owners."""
    if not _helpers._is_unnamed(name, "timer"):
        rows = _helpers._match_rows_by_name(rows, name)
    elif operation == "query_timer":
        rows = [r for r in rows if (r.get("kind") or "plain") in _helpers.COUNTDOWN_KINDS]
    if selector:
        rows = [r for r in rows if _helpers._row_set_seconds(r) == selector]
    return rows


async def read_device_timers(
    action: dict, ha_client: Any, entity_index: Any, destinations: list[TimerDestination]
) -> dict:
    """Use a single scheduler snapshot and group matches by their actual device."""
    operation = action.get("action", "").lower()
    result = {"success": False, "action": operation, "entity_id": None, "new_state": None, "cacheable": False}
    if operation not in {"query_timer", "list_timers"} or not destinations:
        return {**result, "speech": "I couldn't identify the satellites to check."}
    params = action.get("parameters") or {}
    selector = _helpers._timer_duration_selector(params)
    if "timer_duration" in params and selector is None:
        return {**result, "speech": "Which timer duration did you mean?", "voice_followup": True}

    labels = _device_labels(destinations)
    slots = asyncio.Semaphore(_CONCURRENT_DEVICES)
    scheduled, *snapshots = await asyncio.gather(
        _scheduled_rows(set(labels)),
        *(_native_rows(ha_client, entity_index, target, slots) for target in destinations),
    )
    unavailable = []
    rows = scheduled or []
    for target, snapshot in zip(destinations, snapshots, strict=True):
        if snapshot is None:
            unavailable.append(labels[target.device_id])
        else:
            rows.extend(snapshot)

    rows = _matching_rows(rows, operation, (action.get("entity") or "").strip(), selector)

    now = int(time.time())
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(row["origin_device_id"], []).append(_reads._describe_row(row, now))
    parts = [f"On {label}, {'. '.join(grouped[device])}." for device, label in labels.items() if device in grouped]
    if unavailable:
        parts.append(f"I couldn't check native timers on {', '.join(unavailable)}.")
    if scheduled is None:
        parts.append("I couldn't check scheduled timers.")
    partial = bool(unavailable) or scheduled is None
    if not parts:
        parts.append("No matching timers are running on the selected satellites.")
    summary = {
        "devices": len(labels),
        "matched": len(rows),
        "partial": partial,
        "unavailable": unavailable,
        "scheduler_unavailable": scheduled is None,
    }
    if rows:
        result["new_state"] = "paused" if all(row.get("state") == "paused" for row in rows) else "active"
    result["success"] = bool(rows) or (operation == "list_timers" and not partial)
    return {**result, "speech": " ".join(parts), "metadata": {"timer_summary": summary}}
