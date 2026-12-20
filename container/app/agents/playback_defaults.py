"""Expose satellite relationships to the domain LLM without choosing a target."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from app.db.repositories.satellite_profile import SatelliteProfileRepository
from app.entity.visibility import entity_is_visible
from app.models.agent import TaskContext
from app.models.entity_index import EntityIndexEntry
from app.models.satellite_profile import SatelliteProfile

logger = logging.getLogger(__name__)

# Candidate fact for the satellite's preferred music player (admin setting).
_PREFERRED_FACT = "preferred for music"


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
        profile = await _load_profile(ctx.device_id)
        labels: dict[str, str] = {}
        local = {
            entry.entity_id
            for entry in visible
            if entry.entity_id in members or (ctx.area_id and entry.area == ctx.area_id)
        }
        # The device's own player a manually linked player mirrors (only when unambiguous).
        own_players = [
            e.entity_id for e in visible if e.entity_id in members and e.entity_id.startswith("media_player.")
        ]
        own_player = own_players[0] if len(own_players) == 1 else None
        for entry in visible:
            eid = entry.entity_id
            facts = []
            if eid in members:
                facts.append("listening device")
            if ctx.area_id and entry.area == ctx.area_id:
                facts.append("in this room")
            music_assistant = ha_client.cached_entity_platform(eid) == "music_assistant"
            if music_assistant:
                facts.append("Music Assistant")
            if eid == profile.linked_player:
                # A manual link replaces the automatic source facts for this player.
                facts.append("linked to listening device")
                if own_player is not None and own_player != eid:
                    facts.append(f"mirror of {own_player}")
                local.add(eid)
            elif music_assistant:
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
        _mark_preferred_player(profile, visible, labels, local)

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


async def music_player_mirrors(ha_client: Any, visible: list[EntityIndexEntry]) -> dict[str, str]:
    """Map visible Music Assistant players to their physical speakers, including idle remote ones."""
    platform = getattr(ha_client, "cached_entity_platform", None)
    if not callable(platform):
        return {}
    players = {entry.entity_id for entry in visible if entry.entity_id.startswith("media_player.")}
    music = {eid for eid in players if platform(eid) == "music_assistant"}
    native = players - music
    if not music or not native:
        return {}

    mirrors = {}
    sources = getattr(ha_client, "cached_media_player_sources", None)
    if callable(sources):
        for eid in music:
            linked = sources(eid)
            if isinstance(linked, tuple) and len(linked) == 1 and linked[0] in native:
                mirrors[eid] = linked[0]

    # Universal player IDs may have no registry source. A profile identifies the speaker,
    # whereas a preferred destination can be a completely different device.
    members_for = getattr(ha_client, "cached_entities_for_device", None)
    if not callable(members_for):
        return mirrors
    try:
        profiles = await SatelliteProfileRepository.list_all()
    except Exception:
        logger.debug("Satellite profiles unavailable for music links", exc_info=True)
        return mirrors
    claimed = set()
    for device_id, profile in profiles.items():
        player = profile.linked_player
        if not player or player not in music:
            continue
        members = members_for(device_id)
        if not isinstance(members, tuple) or not any(e.startswith("assist_satellite.") for e in members):
            continue
        own = native.intersection(members)
        mirrors.pop(player, None)
        if player not in claimed and len(own) == 1 and player not in members:
            mirrors[player] = next(iter(own))
        claimed.add(player)
    return mirrors


async def _load_profile(device_id: str) -> SatelliteProfile:
    """Return the satellite's profile; a failure yields an empty profile so the other defaults survive."""
    try:
        return await SatelliteProfileRepository.get(device_id)
    except Exception:
        logger.debug("Satellite profile unavailable for %s", device_id, exc_info=True)
        return SatelliteProfile()


def _mark_preferred_player(
    profile: SatelliteProfile, visible: list[EntityIndexEntry], labels: dict[str, str], local: set[str]
) -> None:
    """Label the satellite's preferred music player when the agent may see it and keep it recallable."""
    preferred = profile.preferred_player
    # Only a visible candidate is labelled: a hidden entity never reaches the prompt.
    if not preferred or not any(entry.entity_id == preferred for entry in visible):
        return
    existing = labels.get(preferred)
    labels[preferred] = f"{_PREFERRED_FACT}, {existing}" if existing else _PREFERRED_FACT
    local.add(preferred)
