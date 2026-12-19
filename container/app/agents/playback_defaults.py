"""Expose satellite relationships to the domain LLM without choosing a target."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from app.entity.visibility import entity_is_visible
from app.models.agent import TaskContext
from app.models.entity_index import EntityIndexEntry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PlaybackDefaults:
    labels: dict[str, str]
    local_candidates: frozenset[str]
    assistant_control: EntityIndexEntry | None
    separate_volume: bool


request_playback: ContextVar[PlaybackDefaults | None] = ContextVar("request_playback", default=None)


async def satellite_playback_defaults(
    ctx: TaskContext | None, ha_client: Any, visible: list[EntityIndexEntry], agent_id: str, entity_index: Any
) -> PlaybackDefaults | None:
    """Keep local candidates in recall and annotate facts from the device registry."""
    if not ctx or not ctx.device_id or not hasattr(ha_client, "cached_entities_for_device"):
        return None
    try:
        members = ha_client.cached_entities_for_device(ctx.device_id)
        if members is None:
            await ha_client.get_entity_registry()
            members = ha_client.cached_entities_for_device(ctx.device_id)
        if not isinstance(members, tuple) or not any(e.startswith("assist_satellite.") for e in members):
            return None
        labels: dict[str, str] = {}
        local = {
            entry.entity_id
            for entry in visible
            if entry.entity_id in members or (ctx.area_id and entry.area == ctx.area_id)
        }
        for entry in visible:
            eid = entry.entity_id
            facts = []
            if eid in members:
                facts.append("listening device")
            if ctx.area_id and entry.area == ctx.area_id:
                facts.append("in this room")
            if ha_client.cached_entity_platform(eid) == "music_assistant":
                facts.append("Music Assistant")
                for source in ha_client.cached_media_player_sources(eid):
                    if source in members:
                        facts.append("linked to listening device")
                        local.add(eid)
                    else:
                        facts.append("linked to another device")
                    if source in local:
                        facts.append(f"mirror of {source}")
            if facts:
                labels[eid] = ", ".join(facts)

        numbers = [eid for eid in members if eid.startswith("number.") and ha_client.cached_is_assistant_volume(eid)]
        control = None
        if len(numbers) == 1 and await entity_is_visible(agent_id, numbers[0], entity_index):
            entry = await entity_index.get_by_id_async(numbers[0])
            if entry is not None and entry.entity_id == numbers[0]:
                control = entry
                labels[entry.entity_id] = "listening device, separate assistant volume, volume actions only"
        return PlaybackDefaults(labels, frozenset(local), control, bool(numbers))
    except Exception:
        logger.debug("Satellite playback registry unavailable", exc_info=True)
        return None
