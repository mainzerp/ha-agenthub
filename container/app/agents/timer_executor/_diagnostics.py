"""Read-only snapshot of one satellite's native timer capabilities and countdowns."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from app.ha_client.rest import allow_internal_ha_service_calls

from ._native import _current
from ._native_target import _candidates, _device_registry, _state_value, _supports_create, _visible


async def _probe(ha_client: Any, entity_index: Any, candidates: list[str]) -> tuple[dict, str | None]:
    """Keep the entity ID private until the timer agent has resolved it exactly."""
    if len(candidates) != 1:
        return {"entity_id": None, "status": "ambiguous" if candidates else "missing"}, None
    entity_id = candidates[0]
    try:
        visible = await _visible(entity_index, entity_id)
    except Exception:
        return {"entity_id": None, "status": "error"}, None
    if not visible:
        return {"entity_id": None, "status": "not_visible"}, None
    try:
        row = await ha_client.get_state(entity_id)
    except Exception:
        return {"entity_id": entity_id, "status": "error"}, None
    value = _state_value(row, entity_id)
    if value is None or (entity_id.startswith("binary_sensor.") and value not in ("on", "off")):
        return {"entity_id": entity_id, "status": "unavailable"}, None
    status = "read_only" if entity_id.startswith("timer_list.") and not _supports_create(row) else "ready"
    return {"entity_id": entity_id, "status": status}, value


async def _timer_snapshot(ha_client: Any, list_id: str) -> list[dict] | None:
    with allow_internal_ha_service_calls("timer-agent"):
        rows = await _current(ha_client, list_id)
    if rows is None:
        return None
    return [
        {
            "name": row.get("name"),
            "status": row["status"],
            "remaining": math.ceil(row["remaining"]),
            "created_duration": math.ceil(row["created_duration"]),
        }
        for row in rows
    ]


async def native_timer_diagnostics(ha_client: Any, entity_index: Any, device_id: str) -> dict | None:
    """Require a current device link and visible satellite before inspecting any controls."""
    if entity_index is None:
        raise RuntimeError("The entity index is unavailable")
    registry = await _device_registry(ha_client, device_id)
    if registry is None:
        raise RuntimeError("A current entity registry is unavailable")
    satellite, _ = await _probe(ha_client, entity_index, _candidates(registry, device_id, "assist_satellite"))
    if not satellite["entity_id"]:
        if satellite["status"] == "error":
            raise RuntimeError("Unable to verify satellite visibility")
        return None
    (timer_list, _), (sensor, ringing), (button, _) = await asyncio.gather(
        _probe(ha_client, entity_index, _candidates(registry, device_id, "timer_list")),
        _probe(ha_client, entity_index, _candidates(registry, device_id, "binary_sensor")),
        _probe(ha_client, entity_index, _candidates(registry, device_id, "button")),
    )
    online = satellite["status"] == "ready"
    timers = None
    if online and timer_list["status"] in ("ready", "read_only"):
        timers = await _timer_snapshot(ha_client, timer_list["entity_id"])
    return {
        "device_id": device_id,
        "satellite": satellite,
        "timer_list": timer_list,
        "ringing_sensor": sensor,
        "stop_button": button,
        "can_create": online and timer_list["status"] == "ready",
        "can_stop": online and sensor["status"] == button["status"] == "ready",
        "ringing": ringing == "on" if online and ringing is not None else None,
        "timers": timers,
    }
