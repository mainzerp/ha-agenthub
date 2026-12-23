"""Private, turn-local defaults. Never serialize the owner into an agent task."""

import asyncio
import logging
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

from app.agents.conversation_scope import current_identity
from app.models.agent import TaskContext

if TYPE_CHECKING:
    from app.db.repositories.preferences import PreferenceRepository
    from app.voice import PendingSpeakerLookup

logger = logging.getLogger(__name__)


def clean_memory_text(value: object) -> str:
    """Apply the same single-line input rules to voice and dashboard writes."""
    from app.agents.base import sanitize_untrusted_text

    if not isinstance(value, str) or any(unicodedata.category(char).startswith("C") for char in value):
        raise ValueError("Expected plain text")
    text = " ".join(value.split())
    if text != sanitize_untrusted_text(text) or (value and not text):
        raise ValueError("Invalid memory text")
    return text


class FactIntent(NamedTuple):
    """The classifier alone selects the allowed operation and memory scope."""

    action: Literal["read", "save", "forget"]
    scope: Literal["personal", "household", "both"]


FACT_MARKERS = {
    "[FACT_READ]": FactIntent("read", "both"),
    "[PERSONAL_READ]": FactIntent("read", "personal"),
    "[PERSONAL_SAVE]": FactIntent("save", "personal"),
    "[PERSONAL_FORGET]": FactIntent("forget", "personal"),
    "[HOUSEHOLD_READ]": FactIntent("read", "household"),
    "[HOUSEHOLD_SAVE]": FactIntent("save", "household"),
    "[HOUSEHOLD_FORGET]": FactIntent("forget", "household"),
}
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
    fact_intent: FactIntent | None = None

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
    if live and len(classifications) == 1:
        agent, marker, confidence = classifications[0]
        if agent == "general-agent" and confidence != 0 and (marker == PREFERENCE_MARKER or marker in FACT_MARKERS):
            turn.manage = True
            turn.fact_intent = FACT_MARKERS.get(marker)
            turn.request = user_text
            return
    if any(agent in PREFERENCE_KINDS for agent, _, _ in classifications):
        await turn.load()
        turn.personalized = any(turn.affects(agent) for agent, _, _ in classifications)
