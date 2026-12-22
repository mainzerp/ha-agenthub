"""Resolve an explicit room or household scope without widening local timer commands."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from . import _native, _native_target
from ._destinations import TimerDestination, timer_destinations
from ._multi_read import _device_labels, read_device_timers
from ._timers import _needs_target

_LOGGER = logging.getLogger(__name__)
_DESTINATION_TIMEOUT_S = 2.0
_AREA_ACTIONS = _native._READS | _native._CHANGES.keys() | {"start_timer", "stop_timer_ringing"}


def _ask(speech: str) -> dict:
    return {**_needs_target(speech), "cacheable": False}


async def resolve_timer_scope(action: dict, ha_client: Any, entity_index: Any) -> TimerDestination | dict:
    """Return a final read/clarification or exactly one destination for a write."""
    operation = action.get("action", "").lower()
    params = action.get("parameters") or {}
    if "target_satellite" in params or ("target_area" in params and "timer_scope" in params):
        return _ask("Which single room or satellite should I use?")
    if "timer_scope" in params:
        if params["timer_scope"] != "all" or operation not in _native._READS:
            return _ask("Which one room or satellite should I use for this timer?")
        area = None
    else:
        area = params.get("target_area")
        if not isinstance(area, str) or not area.strip():
            return _ask("Which room did you mean?")
        area = area.strip()
        if operation not in _AREA_ACTIONS:
            return _ask("Which specific satellite should I use for that request?")

    try:
        async with asyncio.timeout(_DESTINATION_TIMEOUT_S):
            destinations = await timer_destinations(ha_client, entity_index, area=area)
            if not destinations:
                if area:
                    return _ask(f"I couldn't find a visible satellite in {area}. Which room or satellite did you mean?")
                return _ask("I couldn't find any visible satellites. Which device did you mean?")
            if operation not in _native._READS:
                if len(destinations) != 1:
                    choices = ", ".join(_device_labels(destinations).values())
                    return _ask(f"Which satellite in {area} should I use? {choices}.")
                target = destinations[0]
                # An offline remote device must never redirect a command to the origin.
                if not await _native_target._state(ha_client, target.entity_id):
                    return {"success": False, "cacheable": False, "speech": f"{target.name} is unavailable."}
                return target
    except Exception:
        _LOGGER.debug("Could not verify timer destinations", exc_info=True)
        return {"success": False, "cacheable": False, "speech": "I couldn't verify the satellite destinations."}

    return await read_device_timers(action, ha_client, entity_index, destinations)
