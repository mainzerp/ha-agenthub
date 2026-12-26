"""Voice follow-up decision shared by every finalization path.

A voice follow-up reopens the satellite microphone right after TTS playback
without a wake word. While a voice-profile enrollment is armed, every voice
turn becomes an enrollment sample, so a follow-up turn would record the tail
of the assistant's own voice (and turn every reply into another sample).
Follow-ups are therefore suppressed for the whole turn while enrollment is
armed: no voice follow-up flag and no organic follow-up hint for mediation.
The spoken text is unchanged (a clarifying question is still spoken and kept
as the pending question; only the microphone stays closed).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from app.agents.base import UNTRUSTED_NAME_MAX_CHARS, sanitize_untrusted_text
from app.analytics.tracer import record_request_attribute
from app.models.agent import source_allows_voice_followup
from app.voice.service import enrollment_active

__all__ = [
    "FOLLOWUP_SUPPRESSED_ATTR",
    "FOLLOWUP_SUPPRESSED_ENROLLMENT",
    "choices_from_metadata",
    "organic_followup_allowed",
    "resolve_voice_followup",
    "spoken_choices",
]

FOLLOWUP_SUPPRESSED_ATTR = "followup_suppressed"
FOLLOWUP_SUPPRESSED_ENROLLMENT = "enrollment"
_MAX_CHOICES = 15


def choices_from_metadata(metadata: Any) -> tuple[str, ...]:
    """Read optional A2A hints without trusting custom agents' payloads."""
    names = metadata.get("followup_choices") if isinstance(metadata, dict) else None
    if not isinstance(names, (list, tuple)) or not 2 <= len(names) <= _MAX_CHOICES:
        return ()
    return tuple(name for name in names if isinstance(name, str) and 0 < len(name) <= UNTRUSTED_NAME_MAX_CHARS)


def spoken_choices(question: str, names: Iterable[str]) -> tuple[str, ...]:
    """Keep distinct full labels in speech order, never infer intent from a reply.

    Run on the agent question and again after mediation, which can reorder
    or omit choices. A longer label takes precedence over a nested one.
    """
    text = sanitize_untrusted_text(question, 0).casefold()
    labels = {}
    for raw in names:
        if not isinstance(raw, str) or not 0 < len(raw) <= UNTRUSTED_NAME_MAX_CHARS:
            continue
        name = sanitize_untrusted_text(raw, UNTRUSTED_NAME_MAX_CHARS)
        if name and name.casefold() in text:
            labels[name.casefold()] = name
    if not 2 <= len(labels) <= _MAX_CHOICES:
        return ()
    alternatives = "|".join(re.escape(key) for key in sorted(labels, key=len, reverse=True))
    matches = re.findall(r"(?<!\w)(?:" + alternatives + r")(?!\w)", text)
    if len(matches) < 2 or len(set(matches)) != len(matches):
        return ()
    return tuple(labels[key] for key in matches)


def _record_suppressed(span_collector: Any, span_metadata: dict[str, Any] | None) -> None:
    if span_metadata is not None:
        span_metadata[FOLLOWUP_SUPPRESSED_ATTR] = FOLLOWUP_SUPPRESSED_ENROLLMENT
    if span_collector is not None:
        record_request_attribute(span_collector, FOLLOWUP_SUPPRESSED_ATTR, FOLLOWUP_SUPPRESSED_ENROLLMENT)


async def resolve_voice_followup(
    followup_question: bool,
    source: str | None,
    *,
    span_collector: Any = None,
    span_metadata: dict[str, Any] | None = None,
) -> bool:
    """Return whether the turn's final result requests a voice follow-up.

    ``followup_question`` is the merged agent/mediation signal. Text-only
    sources never request one; an armed enrollment suppresses it and records
    ``followup_suppressed: "enrollment"`` on ``span_metadata`` and the root span.
    """
    if not followup_question or not source_allows_voice_followup(source):
        return False
    if await enrollment_active():
        _record_suppressed(span_collector, span_metadata)
        return False
    return True


async def organic_followup_allowed(span_collector: Any = None) -> bool:
    """False while enrollment is armed: mediation must not add a closing follow-up question."""
    if await enrollment_active():
        _record_suppressed(span_collector, None)
        return False
    return True
