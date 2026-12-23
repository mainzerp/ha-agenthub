"""Private, turn-local defaults. Never serialize the owner into an agent task."""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.agents.conversation_scope import current_identity
from app.models.agent import TaskContext

if TYPE_CHECKING:
    from app.db.repositories.preferences import PreferenceRepository
    from app.voice import PendingSpeakerLookup

logger = logging.getLogger(__name__)

PREFERENCE_MARKER = "[PREFERENCE]"
PREFERENCE_KINDS = {
    "light-agent": {"lighting"},
    "music-agent": {"music_player", "music", "station", "playlist"},
    "media-agent": {"music_player"},
}


def preference_repository() -> "type[PreferenceRepository]":
    from app.db.repositories.preferences import PreferenceRepository

    return PreferenceRepository


@dataclass(slots=True)
class PreferenceTurn:
    owner: str | None
    items: list[dict[str, str]] = field(default_factory=list)
    manage: bool = False
    request: str = ""
    area_name: str | None = None
    loaded: bool = False
    personalized: bool = False

    async def load(self) -> None:
        """One bounded read, only for potentially personalized actions."""
        if self.loaded or not self.owner:
            return
        self.loaded = True
        try:
            async with asyncio.timeout(0.2):
                self.items = await preference_repository().list_for(self.owner)
        except Exception:
            logger.warning("Personal defaults unavailable for this turn")

    def affects(self, agent: str) -> bool:
        kinds = PREFERENCE_KINDS.get(agent)
        return bool(kinds and any(row["kind"] in kinds for row in self.items))


def current_preferences() -> PreferenceTurn | None:
    identity = current_identity()
    return identity.preferences if identity else None


async def bind_preferences(context: TaskContext | None, lookup: "PendingSpeakerLookup | None") -> None:
    """Shared HA devices need an early, compatible HA-linked voice match."""
    identity = current_identity()
    if identity is None or context is None:
        return
    turn = identity.preferences = PreferenceTurn(None, area_name=context.area_name)
    if identity.isolated_turn or context.injection_detected or context.background_event or context.sequential_send:
        return
    if context.source == "openai" and not context.device_id:
        turn.owner = context.user_id or None
    elif context.source == "ha" and identity.speaker_profile_id is not None and lookup is not None:
        linked = await lookup.wait_ha_user_id()
        if linked and (not context.user_id or context.user_id == linked):
            turn.owner = linked


async def requires_live_resolution(agent: str) -> bool:
    turn = current_preferences()
    if turn is None or agent not in PREFERENCE_KINDS:
        return False
    await turn.load()
    return turn.affects(agent)


async def prepare_preferences(
    classifications: list[tuple[str, str, float | None]], user_text: str, *, live: bool
) -> None:
    """Only a single live classifier decision can grant the management tool."""
    turn = current_preferences()
    if turn is None:
        return
    if live and len(classifications) == 1 and classifications[0][:2] == ("general-agent", PREFERENCE_MARKER):
        turn.manage = True
        turn.request = user_text
    elif any(agent in PREFERENCE_KINDS for agent, _, _ in classifications):
        await turn.load()
        turn.personalized = any(turn.affects(agent) for agent, _, _ in classifications)
