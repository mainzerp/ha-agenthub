"""Resolve native timer capabilities only on the requesting satellite's HA device."""

from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext
from typing import Any

from app.agents.action_executor import call_service_with_verification
from app.entity.deterministic_resolver import resolve_entity_deterministic_first
from app.ha_client.websocket import EntityRegistryInfo

logger = logging.getLogger(__name__)


async def _visible(entity_index: Any, entity_id: str) -> bool:
    # The registry supplies an exact ID. Never substitute a similar name, alias or area.
    result = await resolve_entity_deterministic_first(
        entity_id,
        entity_index,
        None,
        "timer-agent",
        allowed_domains=frozenset({entity_id.partition(".")[0]}),
        visible_entries=[],
    )
    return result.get("entity_id") == entity_id and result["metadata"]["resolution_path"] == "exact_entity_id"


def _supports_create(row: dict) -> bool:
    # Home Assistant TimerListEntityFeature.CREATE_TIMER is bit 0.
    attributes = row.get("attributes", {})
    if not isinstance(attributes, dict):
        return False
    if "supported_features" not in attributes:
        return True
    features = attributes["supported_features"]
    return type(features) is int and features >= 0 and bool(features & 1)


def _state_value(row: Any, entity_id: str) -> str | None:
    if not isinstance(row, dict) or row.get("entity_id", entity_id) != entity_id:
        return None
    value = row.get("state")
    if not isinstance(value, str) or not value.strip() or value == "unavailable":
        return None
    # An unpressed HA button has no timestamp yet and reports unknown.
    if value == "unknown" and not entity_id.startswith("button."):
        return None
    return value


async def _state(ha_client: Any, entity_id: str, *, require_create: bool = False) -> str | None:
    row = await ha_client.get_state(entity_id)
    value = _state_value(row, entity_id)
    if value and require_create and not _supports_create(row):
        return None
    return value


async def _device_registry(ha_client: Any, device_id: str) -> EntityRegistryInfo | None:
    if not device_id or ha_client is None:
        return None
    registry = await ha_client.get_entity_registry()
    if not isinstance(registry, EntityRegistryInfo):
        return None
    members = registry.entities_by_device.get(device_id, ())
    # HARestClient may return a last-good snapshot after a failed refresh.
    current = getattr(ha_client, "cached_entities_for_device", None)
    if current is not None and current(device_id) != members:
        return None
    return registry


def _candidates(registry: EntityRegistryInfo, device_id: str, domain: str) -> list[str]:
    controls = {"button": registry.stop_ringing_ids, "binary_sensor": registry.timer_ringing_ids}
    return [
        eid
        for eid in registry.entities_by_device.get(device_id, ())
        if eid.startswith(f"{domain}.") and (domain not in controls or eid in controls[domain])
    ]


async def _targets(ha_client: Any, entity_index: Any, device_id: str, *domains: str) -> list[str] | None:
    if entity_index is None:
        return None
    registry = await _device_registry(ha_client, device_id)
    if registry is None:
        return None
    targets = []
    for domain in ("assist_satellite", *domains):
        candidates = _candidates(registry, device_id, domain)
        if len(candidates) != 1 or not await _visible(entity_index, candidates[0]):
            return None
        targets.append(candidates[0])
    return targets


async def resolve_timer_list(
    ha_client: Any, entity_index: Any, device_id: str, *, require_create: bool = False
) -> str | None:
    """Return the unique available list on an available, visible satellite."""
    try:
        targets = await _targets(ha_client, entity_index, device_id, "timer_list")
        if not targets:
            return None
        satellite, timer_list = targets
        states = await asyncio.gather(
            _state(ha_client, satellite), _state(ha_client, timer_list, require_create=require_create)
        )
        if all(states):
            return timer_list
    except Exception:
        logger.debug("Native satellite timer lookup failed", exc_info=True)
    return None


def _reply(speech: str, *, button: str | None = None) -> dict:
    return {"success": bool(button), "entity_id": button, "new_state": None, "speech": speech, "cacheable": False}


async def stop_ringing(ha_client: Any, entity_index: Any, device_id: str) -> dict:
    """Press the dedicated button only while this satellite reports a ringing timer."""
    try:
        targets = await _targets(ha_client, entity_index, device_id, "button", "binary_sensor")
        if not targets:
            return _reply("I cannot access a unique timer ringing sensor and stop button on this satellite.")
        satellite, button, sensor = targets
        if not all(await asyncio.gather(_state(ha_client, satellite), _state(ha_client, button))):
            return _reply("The satellite or its timer stop button is unavailable.")
        ringing = await _state(ha_client, sensor)
        if ringing == "off":
            return _reply("No timer is ringing on this satellite.")
        if ringing != "on":
            return _reply("I cannot tell whether a timer is ringing on this satellite.")
        # The button timestamp only confirms a press. Arm the sensor waiter
        # before the write so a fast ESPHome update cannot be missed.
        expect_state = getattr(ha_client, "expect_state", None)
        waiter = expect_state(sensor, expected="off") if expect_state else nullcontext()
        async with waiter as observed:
            result = await call_service_with_verification(ha_client, "button", "press", button, wait_for_state=False)
        if not result["success"]:
            return _reply("I could not stop the timer sound on this satellite.")
        state = observed.get("new_state") if isinstance(observed, dict) else await _state(ha_client, sensor)
        if state == "off":
            return _reply("The timer stopped ringing.", button=button)
    except Exception:
        logger.warning("Could not check or stop the satellite timer sound", exc_info=True)
    return _reply("I could not confirm that the timer stopped ringing.")
