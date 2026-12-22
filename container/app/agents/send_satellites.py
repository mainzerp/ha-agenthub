"""Visible Assist satellite candidates for the send agent."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

from app.agents.background_actions import _allows_announcement
from app.agents.satellite_targeting import _resolve_device_id_for_entity
from app.entity.deterministic_resolver import resolve_entity_deterministic_first
from app.entity.visibility import filter_visible_results


@dataclass(frozen=True, slots=True)
class SendSatellite:
    entity_id: str
    name: str
    area: str
    aliases: tuple[str, ...]
    is_origin: bool
    available: bool


async def list_send_satellites(entity_index: Any, ha_client: Any, origin_device_id: str | None) -> list[SendSatellite]:
    """List visible candidates, retaining offline or incapable devices for delivery reports."""
    if entity_index is None:
        return []
    entries = await entity_index.list_entries_async(domains={"assist_satellite"})
    candidates = [entry for entry in entries if re.fullmatch(r"assist_satellite\.[a-z0-9_]+", entry.entity_id)]
    visible = await filter_visible_results("send-agent", candidates, entity_index)
    by_id = {entry.entity_id: entry for entry in visible}
    origins: set[str] = set()
    if origin_device_id:
        devices = await asyncio.gather(*(_resolve_device_id_for_entity(ha_client, entity_id) for entity_id in by_id))
        origins = {eid for eid, device in zip(by_id, devices, strict=True) if device == origin_device_id}

    targets = []
    for entity_id, entry in by_id.items():
        device_name = getattr(entry, "device_name", None)
        name = entry.friendly_name or device_name or entity_id
        labels = [device_name, *(getattr(entry, "aliases", None) or [])]
        targets.append(
            SendSatellite(
                entity_id=entity_id,
                name=name,
                area=getattr(entry, "area_name", None) or getattr(entry, "area", None) or "",
                aliases=tuple(dict.fromkeys(label for label in labels if label and label != name)),
                is_origin=entity_id in origins,
                available=_allows_announcement(entity_id, entry),
            )
        )
    return targets


async def revalidate_send_satellites(
    entity_index: Any, ha_client: Any, origin_device_id: str | None, selected: list[SendSatellite]
) -> list[SendSatellite]:
    """Recheck the original snapshot just before delivery, without widening the audience."""
    if not selected:
        return []
    current = set(await list_send_satellites(entity_index, ha_client, origin_device_id))
    safe = []
    for target in dict.fromkeys(selected):
        if not target.available or target not in current:
            continue
        result = await resolve_entity_deterministic_first(
            target.entity_id,
            entity_index,
            entity_matcher=None,
            agent_id="send-agent",
            allowed_domains=frozenset({"assist_satellite"}),
            visible_entries=[],  # Only the direct ID stage may select a recipient.
        )
        if result.get("entity_id") == target.entity_id:
            safe.append(target)
    return safe
