"""Resolve explicit timer areas and house-wide reads to visible Assist devices."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.entity.tokens import fold_text
from app.ha_client.devices import get_device_directory
from app.ha_client.websocket import EntityRegistryInfo

from ._native_target import _candidates, _visible


@dataclass(frozen=True, slots=True)
class TimerDestination:
    device_id: str
    entity_id: str
    name: str
    area_id: str | None
    area_name: str | None


def _area_key(label: str | None) -> str:
    return re.sub(r"[\s_-]+", " ", fold_text(label or "")).strip()


async def timer_destinations(ha_client: Any, entity_index: Any, *, area: str | None) -> list[TimerDestination]:
    """Keep every matching satellite, including offline ones, until the caller chooses a scope."""
    wanted = _area_key(area)
    if area is not None and not wanted:
        return []
    registry = await ha_client.get_entity_registry()
    if not isinstance(registry, EntityRegistryInfo) or entity_index is None:
        raise RuntimeError("Satellite registry or index unavailable")
    if area is not None and getattr(entity_index, "area_assignments_known", True) is False:
        raise RuntimeError("Satellite area assignments unavailable")

    directory = get_device_directory()
    current = getattr(ha_client, "cached_entities_for_device", None)
    targets = []
    for device_id, members in registry.entities_by_device.items():
        satellites = _candidates(registry, device_id, "assist_satellite")
        if not satellites:
            continue
        # A failed registry refresh can return a last-good snapshot. Never
        # drop just one unresolved device and make another look unambiguous.
        if current is not None and current(device_id) != members:
            raise RuntimeError("Stale satellite registry")
        origin = directory.lookup(device_id)
        for entity_id in satellites:
            entry = await entity_index.get_by_id_async(entity_id)
            if entry is None or entry.entity_id != entity_id:
                raise RuntimeError("Incomplete satellite index")
            area_id = getattr(entry, "area", None) or (origin.area_id if origin else None)
            area_name = directory.area_name(area_id) or getattr(entry, "area_name", None)
            if wanted and wanted not in (_area_key(area_id), _area_key(area_name)):
                continue
            if not await _visible(entity_index, entity_id):
                continue
            if len(satellites) != 1 or registry.device_ids.get(entity_id) != device_id:
                raise RuntimeError("Ambiguous satellite device link")
            name = (origin.name if origin else None) or entry.friendly_name or entity_id
            targets.append(TimerDestination(device_id, entity_id, name, area_id, area_name))
    return sorted(targets, key=lambda target: (target.name.casefold(), target.device_id))
