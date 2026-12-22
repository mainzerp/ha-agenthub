"""Short-lived informational context across HA sessions and devices for one speaker."""

from __future__ import annotations

import time
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from app.agents.climate_executor import WEATHER_ACTIONS
from app.agents.personalization import identified_speaker, speaker_profile_id
from app.agents.turn_scope import SPEAKER_SCOPE_WAIT_S, turns_are_fresh
from app.models.agent import TaskContext

TOPIC_TTL_SECONDS = 300
_MAX_SPEAKERS = 128
TOPIC_MARKER = "[TOPIC]"


@dataclass(frozen=True, slots=True)
class _Exchange:
    device_id: str
    user_id: str | None
    question: str
    answer: str
    expires: float
    conversation_id: str | None = None


@dataclass(slots=True)
class TopicHint:
    """One classification's independent view of a previous exchange."""

    question: str
    answer: str
    used: bool = False


# Bound around the classifier call only. Never copied into agent-bound history.
classification_topic: ContextVar[TopicHint | None] = ContextVar("classification_topic", default=None)


def _informational(agent_id: str, action: Any) -> bool:
    if agent_id == "general-agent":
        return action is None
    if agent_id != "climate-agent":
        return False
    if hasattr(action, "model_dump"):
        action = action.model_dump()
    return bool(
        isinstance(action, dict)
        and action.get("success")
        and not action.get("multi_action")
        and action.get("action") in WEATHER_ACTIONS
    )


class SpeakerTopics:
    """Keep at most one completed exchange per voice profile, in process memory only."""

    def __init__(self) -> None:
        self._recent: OrderedDict[int, _Exchange] = OrderedDict()

    def _expire(self) -> None:
        now = time.monotonic()
        while self._recent and next(iter(self._recent.values())).expires <= now:
            self._recent.popitem(last=False)

    def record(
        self,
        ctx: TaskContext | None,
        question: str,
        answer: str,
        *,
        agent_id: str,
        action: Any,
        complete: bool,
        conversation_id: str | None = None,
    ) -> None:
        if not ctx or ctx.source != "ha" or not ctx.device_id:
            return
        profile = speaker_profile_id(ctx)
        if profile is None:
            return
        self._expire()
        self._recent.pop(profile, None)
        if (
            not complete
            or not question
            or not answer
            or ctx.injection_detected
            or ctx.pending_question
            or not identified_speaker(ctx)
            or not _informational(agent_id, action)
        ):
            return
        self._recent[profile] = _Exchange(
            device_id=ctx.device_id,
            user_id=ctx.user_id,
            question=question[:300],
            answer=answer[:300],
            expires=time.monotonic() + TOPIC_TTL_SECONDS,
            conversation_id=conversation_id,
        )
        if len(self._recent) > _MAX_SPEAKERS:
            self._recent.popitem(last=False)

    async def lookup(
        self, ctx: TaskContext | None, speaker_lookup: Any, turns: list[dict], *, conversation_id: str | None = None
    ) -> TopicHint | None:
        self._expire()
        if (
            not self._recent
            or not ctx
            or ctx.source != "ha"
            or not ctx.device_id
            or ctx.pending_question
            or ctx.is_followup
            or ctx.injection_detected
            or speaker_lookup is None
            or (turns and turns_are_fresh(turns))
        ):
            return None
        # With local history the speaker-change check has already spent the peek budget.
        profile = await speaker_lookup.peek_profile_id(0.0 if turns else SPEAKER_SCOPE_WAIT_S)
        if not isinstance(profile, int) or isinstance(profile, bool):
            return None
        previous = self._recent.get(profile)
        if not previous or previous.expires <= time.monotonic() or previous.user_id != ctx.user_id:
            return None
        # On the same device, only a new, empty session needs a topic hint.
        # Never inject a second copy into an existing conversation.
        if previous.device_id == ctx.device_id and (
            turns or not conversation_id or not previous.conversation_id or previous.conversation_id == conversation_id
        ):
            return None
        if ctx.user_id:
            linked = await speaker_lookup.wait_ha_user_id()
            if linked and linked != ctx.user_id:
                return None
        return TopicHint(previous.question, previous.answer)
