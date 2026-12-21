"""Device-local HA countdowns. A native write never falls through to the scheduler."""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any

from . import _helpers, _reads, _timers
from ._native_target import resolve_timer_list, stop_ringing

_LOGGER = logging.getLogger(__name__)
_CHANGES = {
    "cancel_timer": ("cancel_timer", "idle", "Cancelled"),
    "finish_timer": ("finish_timer", "finished", "Finished"),
    "pause_timer": ("pause_timer", "paused", "Paused"),
    "resume_timer": ("unpause_timer", "active", "Resumed"),
    "extend_timer": ("add_time", None, "Extended"),
}
_READS = {"query_timer", "list_timers"}
_UNCERTAIN = "I couldn't confirm the timer change. Check the device's timers before trying again."


def _result(action, list_id, speech, *, success=False, state=None, timer_id=None):
    metadata = {"timer_list": list_id}
    if timer_id:
        metadata["native_timer_id"] = timer_id
    return {
        "action": action,
        "success": success,
        "entity_id": list_id,
        "new_state": state,
        "speech": speech,
        "cacheable": False,
        "metadata": metadata,
    }


async def _call(client, list_id, service, data):
    response = service in {"create_timer", "get_timers"}
    try:
        result = await client.call_service(
            "timer_list", service, entity_id=list_id, service_data=data, return_response=response
        )
    except Exception:
        _LOGGER.warning("HA timer list call failed for %s on %s", service, list_id, exc_info=True)
        return None
    if response:
        payload = result.get(list_id) if isinstance(result, dict) else None
        return payload if isinstance(payload, dict) else None
    # An empty list of changed HA states is a successful service response.
    return result


async def _create(client, list_id, name, seconds):
    data: dict[str, Any] = {"duration": seconds}
    if not _helpers._is_unnamed(name, "timer") and not _helpers._names_duration(name, seconds):
        data["name"] = name
    response = await _call(client, list_id, "create_timer", data)
    timer_id = (response or {}).get("timer_id")
    if not isinstance(timer_id, str) or not timer_id.strip():
        return _result("start_timer", list_id, _UNCERTAIN)
    label = _helpers._timer_label(name, seconds)
    speech = f"Started {label} for {_helpers._format_duration_human(seconds)}."
    return _result("start_timer", list_id, speech, success=True, state="active", timer_id=timer_id)


async def _current(client, list_id) -> list[dict] | None:
    """Reject partial snapshots so malformed entries cannot hide a second match."""
    response = await _call(client, list_id, "get_timers", {"status": ["active", "paused"]})
    timers = (response or {}).get("timers")
    if not isinstance(timers, list):
        return None
    seen = set()
    current = []
    for timer in timers:
        if not isinstance(timer, dict):
            return None
        if timer.get("status") in ("finished", "cancelled"):
            continue
        timer_id = timer.get("timer_id")
        if not isinstance(timer_id, str) or not timer_id.strip() or timer_id in seen:
            return None
        if timer.get("status") not in ("active", "paused"):
            return None
        if timer.get("name") is not None and not isinstance(timer["name"], str):
            return None
        for value in (timer.get("created_duration"), timer.get("remaining")):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                return None
        seen.add(timer_id)
        current.append(timer)
    return current


def _as_row(timer, now):
    """Adapt a native timer to the shared label, selector and clarification helpers."""
    remaining = math.ceil(timer["remaining"])
    return {
        "native": timer,
        "logical_name": timer.get("name"),
        "duration_seconds": timer["created_duration"],
        "state": "paused" if timer["status"] == "paused" else "pending",
        "fires_at": now + remaining,
        "payload_json": json.dumps({"paused_remaining_seconds": remaining}),
    }


async def _change(client, list_id, action, row, seconds):
    service, state, verb = _CHANGES[action]
    timer = row["native"]
    timer_id = timer["timer_id"]
    label = _helpers._row_label(row)
    if state == timer["status"]:
        speech = f"{label} is already {state}."
        return _result(action, list_id, speech, success=True, state=state, timer_id=timer_id)
    data = {"timer_id": timer_id}
    if action == "extend_timer":
        data["duration"] = seconds
    result = await _call(client, list_id, service, data)
    # The HA entity state is a count. Only the list can confirm a particular timer changed.
    after = await _current(client, list_id) if result is not None else None
    if after is None:
        return _result(action, list_id, _UNCERTAIN, timer_id=timer_id)
    updated = next((item for item in after if item["timer_id"] == timer_id), None)
    if action == "extend_timer":
        confirmed = updated is not None and updated["remaining"] > timer["remaining"]
        state = updated["status"] if updated else None
    elif action in {"cancel_timer", "finish_timer"}:
        confirmed = updated is None
    else:
        confirmed = updated is not None and updated["status"] == state
    if not confirmed:
        return _result(action, list_id, _UNCERTAIN, timer_id=timer_id)
    return _result(action, list_id, f"{verb} {label}.", success=True, state=state, timer_id=timer_id)


async def try_native_timer(action, ha_client, entity_index, *, device_id, area_id) -> dict | None:
    """Return None only when the existing scheduler can safely handle this action."""
    operation = action.get("action", "").lower()
    params = action.get("parameters") or {}
    name = (action.get("entity") or "").strip()
    if operation == "stop_timer_ringing":
        if not device_id:
            return _timers._needs_target("Which satellite is ringing?")
        if not _helpers._is_unnamed(name, "timer") or "timer_duration" in params:
            return _timers._needs_target("Should I silence all timer alerts ringing on that satellite?")
        return await stop_ringing(ha_client, entity_index, device_id)
    if operation not in _CHANGES and operation not in _READS and operation != "start_timer":
        return None
    selector = _helpers._timer_duration_selector(params)
    if "timer_duration" in params and selector is None:
        return _timers._needs_target("Which timer duration did you mean?")
    if not device_id:
        return None
    list_id = await resolve_timer_list(ha_client, entity_index, device_id, require_create=operation == "start_timer")
    if not list_id:
        return None
    seconds = None
    if operation in {"start_timer", "extend_timer"}:
        seconds = _helpers._parse_duration_seconds(str(params.get("duration", "")))
        if not seconds or seconds <= 0:
            return _timers._needs_target("For how long?")
        if operation == "start_timer":
            return await _create(ha_client, list_id, name, seconds)

    timers = await _current(ha_client, list_id)
    if timers is None:
        return _result(operation, list_id, "I couldn't check the timers on this satellite.")
    now = int(time.time())
    rows = [_as_row(timer, now) for timer in timers]
    scheduler = _helpers._get_scheduler()
    if scheduler is not None:
        rows += await _reads._list_scoped(
            scheduler, area_id=area_id, device_id=device_id, kinds=_helpers.TIMER_KINDS, states=_reads._LISTED_STATES
        )
    if operation != "list_timers":
        if _helpers._is_unnamed(name, "timer"):
            rows = [r for r in rows if (r.get("kind") or "plain") in _helpers.COUNTDOWN_KINDS]
        else:
            rows = _helpers._match_rows_by_name(rows, name)
        if selector:
            rows = [r for r in rows if _helpers._row_set_seconds(r) == selector]
    if not rows:
        if operation == "list_timers":
            return _result(operation, list_id, "No timers are currently running.", success=True)
        return {**_timers._not_found(name, selector), "cacheable": False}
    if operation in _READS:
        speech = ". ".join(_reads._describe_row(row, now) for row in rows) + "."
        state = "paused" if all(row.get("state") == "paused" for row in rows) else "active"
        return _result(operation, list_id, speech, success=True, state=state)
    if len(rows) > 1:
        return _timers._ambiguous(rows, operation.removesuffix("_timer"))
    if "native" not in rows[0]:
        return None
    return await _change(ha_client, list_id, operation, rows[0], seconds)
