"""Base class for agents that parse LLM output into HA actions.

Also provides the config-driven :class:`_ConfigurableDomainAgent` and
the :class:`DomainAgent` type alias for external imports.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect as _inspect
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from pydantic import ValidationError

from app.agents import (
    automation_executor,
    climate_executor,
    cover_executor,
    light_executor,
    media_executor,
    music_executor,
    presence_executor,
    scene_executor,
    security_executor,
    vacuum_executor,
)
from app.agents.action_executor import (
    _MAX_ACTIONS_PER_TURN,
    VERIFY_REACHED,
    VERIFY_UNVERIFIED,
    find_rejected_action_objects,
    parse_actions,
    parse_actions_capped,
    reset_request_candidate_ids,
    reset_request_visible_entries,
    reset_verify_records,
    set_request_candidate_ids,
    set_request_visible_entries,
    start_verify_records,
    unverified_speech,
)
from app.agents.approval import build_approval_result
from app.agents.approval_gate import approval_is_interactive, close_approval_collector, open_approval_collector
from app.agents.base import (
    UNTRUSTED_DATA_NOTE,
    UNTRUSTED_NAME_MAX_CHARS,
    UNTRUSTED_STATE_MAX_CHARS,
    UNTRUSTED_TEXT_MAX_CHARS,
    BaseAgent,
    _render_prompt_template,
    _weekday_suffix,
    language_code_to_name,
    sanitize_untrusted_text,
    wrap_untrusted_data,
)
from app.agents.decorator import agent
from app.agents.followup import spoken_choices
from app.agents.playback_defaults import music_player_mirrors, request_playback, satellite_playback_defaults
from app.agents.preference_hints import preference_hints, preferred_player_ids
from app.analytics.tracer import _optional_span
from app.entity.tokens import FuzzyTokenMatcher, entry_field_tokens, normalize_tokenize, token_in_query
from app.entity.visibility import filter_visible_results
from app.models.agent import (
    ActionExecuted,
    AgentCard,
    AgentError,
    AgentErrorCode,
    DispatchTask,
    ExecutedCommand,
    TaskContext,
    TaskResult,
)
from app.models.visual import parse_visual_response
from app.security.redaction import REDACTED, is_sensitive_key, redact_sensitive_text, redact_sensitive_values

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _MusicFacts:
    areas: dict[str, str] = field(default_factory=dict)
    mirrors: dict[str, str] = field(default_factory=dict)


_request_music_facts: contextvars.ContextVar[_MusicFacts | None] = contextvars.ContextVar(
    "request_music_facts", default=None
)

_JSON_FENCE_RE = re.compile(r"```json\s*\n?.*?\n?\s*```", re.DOTALL)
_RAW_JSON_OBJ_RE = re.compile(r'\{[^{}]*"action"\s*:.*?\}', re.DOTALL)

# Per-request state for the currently handled task. Agent instances are
# singletons, so these must be ContextVars: two concurrent requests to the
# same agent would otherwise overwrite each other's context.
_current_task_var: contextvars.ContextVar[DispatchTask | None] = contextvars.ContextVar(
    "actionable_current_task", default=None
)
_current_task_context_var: contextvars.ContextVar[TaskContext | None] = contextvars.ContextVar(
    "actionable_current_task_context", default=None
)


def strip_json_blocks(text: str) -> str:
    """Remove JSON code fences and raw JSON action objects from text."""
    text = _JSON_FENCE_RE.sub("", text)
    text = _RAW_JSON_OBJ_RE.sub("", text)
    return text.strip() or "Sorry, I could not process that request."


# Deterministic localized not-found clarification, used as the fallback
# when the LLM clarifying-question call fails or returns empty (the turn
# must never die on an LLM error). Template dict mirrors the localized
# fallback pattern in ``background_actions.py`` (de/en, English fallback,
# ASCII-only German).
_NOT_FOUND_SPEECH_TEMPLATES = {
    "de": "Ich konnte '{entity}' nicht finden. Welches Geraet meinst du?",
    "en": "I could not find '{entity}'. Which device did you mean?",
}


def _not_found_speech(entity_query: str, language: str | None) -> str:
    """Build the deterministic localized not-found clarification speech."""
    lang = (language or "en").lower().split("-", 1)[0]
    template = _NOT_FOUND_SPEECH_TEMPLATES.get(lang, _NOT_FOUND_SPEECH_TEMPLATES["en"])
    return template.format(entity=entity_query)


def _default_result_speech(result: dict) -> str:
    """Fallback speech when an executor returned no ``speech`` after running."""
    if result.get("success"):
        return "Done."
    return "Sorry, I could not complete that action."


# Deterministic speech when the LLM emitted an action object that failed
# validation (e.g. ``{"action": "turn_on", "entity": null}``). The prose
# around such an object may claim success ("Done, the light is on") although
# nothing executed, so it is never spoken. Same de/en template pattern as
# ``_NOT_FOUND_SPEECH_TEMPLATES``.
_INVALID_ACTION_TARGET_SPEECH = {
    "de": "Entschuldigung, ich konnte nicht erkennen, welches Geraet du meinst. Welches Geraet soll ich verwenden?",
    "en": "Sorry, I could not tell which device you meant. Which device should I use?",
}
_INVALID_ACTION_SPEECH = {
    "de": "Entschuldigung, das konnte ich nicht ausfuehren. Kannst du das anders formulieren?",
    "en": "Sorry, I could not carry that out. Could you rephrase it?",
}


def _invalid_action_speech(
    rejected: list[dict], language: str | None, entity_actions: frozenset[str] | None = None
) -> str:
    """Localized clarification for a rejected (invalid) action object.

    A missing target only asks "which device" for an action that needs one:
    ``entity_actions`` is the agent's declaration (``None``: every action).
    Any other rejected object (e.g. an unknown action name) gets the generic
    rephrase request.
    """
    lang = (language or "en").lower().split("-", 1)[0]
    missing_target = any(
        isinstance(obj.get("action"), str)
        and obj.get("action", "").strip()
        and (entity_actions is None or obj.get("action", "").strip().lower() in entity_actions)
        and not str(obj.get("entity") or "").strip()
        and not str(obj.get("entity_id") or "").strip()
        for obj in rejected
    )
    templates = _INVALID_ACTION_TARGET_SPEECH if missing_target else _INVALID_ACTION_SPEECH
    return templates.get(lang, templates["en"])


# Agent confirmation sentence: an action block may carry an optional
# ``confirmation`` -- one short sentence in the user's language describing the
# target state after success. The LLM writes it BEFORE execution, so it is
# spoken only when the executor verified the target state (``reached``) and
# the sentence passes ``_plausible_confirmation``; otherwise the executor's
# template / hedge speech stays. ``speech_source`` records which one was
# spoken (``TaskResult.metadata["speech_source"]``).
SPEECH_SOURCE_CONFIRMATION = "confirmation"
SPEECH_SOURCE_TEMPLATE = "template"
SPEECH_SOURCE_LLM = "llm"
SPEECH_SOURCE_MIXED = "mixed"

_CONFIRMATION_MAX_CHARS = 160
_CONFIRMATION_TRACE_MAX_CHARS = 200
# A confirmation is one declarative sentence: no question, no markup, no links.
_CONFIRMATION_FORBIDDEN = ("?", "{", "}", "`", "[", "]", "\n", "\r")
_NUMBER_GROUP_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Top-level action keys that are not values the confirmation may quote.
_CONFIRMATION_IGNORED_KEYS = frozenset({"action", "confirmation", "condition"})


def _number_digits(text: str) -> str:
    """Digits-only form of a number group ("4.000" -> "4000", "50,5" -> "505")."""
    return text.replace(".", "").replace(",", "")


def _number_forms(value: Any) -> set[str]:
    """Digits-only forms of every number group inside ``value``."""
    forms = {_number_digits(group) for group in _NUMBER_GROUP_RE.findall(str(value))}
    if isinstance(value, float) and value.is_integer():
        forms.add(str(int(value)))
    return forms


def _collect_action_values(action: dict) -> tuple[list[Any], list[str]]:
    """Split an action's leaf values into quotable values and secret values.

    Walks the top-level keys (``entity``, ``entity_id``, ``parameters``, ...)
    and flattens nested dicts and lists. Values under a sensitive key
    (``is_sensitive_key``: code, pin, password, ...) are secrets.
    """
    allowed: list[Any] = []
    secrets: list[str] = []

    def _walk(value: Any, secret: bool) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                _walk(item, secret or is_sensitive_key(key))
        elif isinstance(value, (list, tuple)):
            for item in value:
                _walk(item, secret)
        elif value is None or isinstance(value, bool):
            return
        elif secret:
            text = str(value).strip()
            if text:
                secrets.append(text)
        elif isinstance(value, (int, float, str)):
            allowed.append(value)

    for key, value in action.items():
        if key not in _CONFIRMATION_IGNORED_KEYS:
            _walk(value, is_sensitive_key(key))
    return allowed, secrets


def _plausible_confirmation(raw: Any, action: dict, friendly_name: str | None) -> tuple[str | None, str | None]:
    """Validate an LLM confirmation sentence against the executed action.

    Returns ``(sentence, None)`` when it may be spoken, else
    ``(None, reason)`` with a short rejection code (``invalid_text``,
    ``too_long``, ``sensitive``, ``number_mismatch``). Every number in the
    sentence must equal (digits only) a value the action carried or the
    device name, so the LLM cannot claim a value it did not request.
    """
    if not isinstance(raw, str):
        return None, "invalid_text"
    if any(marker in raw for marker in _CONFIRMATION_FORBIDDEN) or "http" in raw.lower():
        return None, "invalid_text"
    text = sanitize_untrusted_text(raw, 0)
    if not text:
        return None, "invalid_text"
    if len(text) > _CONFIRMATION_MAX_CHARS:
        return None, "too_long"
    allowed, secrets = _collect_action_values(action)
    groups = [_number_digits(group) for group in _NUMBER_GROUP_RE.findall(text)]
    lowered = text.casefold()
    for secret in secrets:
        if secret.casefold() in lowered:
            return None, "sensitive"
        if _NUMBER_GROUP_RE.fullmatch(secret) and _number_digits(secret) in groups:
            return None, "sensitive"
    if groups:
        allowed_forms: set[str] = set()
        for value in [*allowed, friendly_name]:
            if value is not None:
                allowed_forms |= _number_forms(value)
        if any(group not in allowed_forms for group in groups):
            return None, "number_mismatch"
    return text, None


def _trace_confirmation(raw: Any, action: dict) -> str:
    """Bounded, redacted confirmation text for the ``ha_action`` span."""
    text = sanitize_untrusted_text(raw, _CONFIRMATION_TRACE_MAX_CHARS)
    _allowed, secrets = _collect_action_values(action)
    for secret in secrets:
        text = text.replace(secret, REDACTED)
    return redact_sensitive_text(text)


def _relevant_verify_records(result: dict, verify_records: list[dict]) -> list[dict]:
    """Verification records of the result's entity (all records when it has none)."""
    entity_id = result.get("entity_id")
    return [rec for rec in verify_records if not entity_id or rec.get("entity_id") == entity_id]


def _merge_speech_sources(sources: list[str]) -> str:
    """One ``speech_source`` for several spoken parts (``mixed`` when they differ)."""
    unique = set(sources)
    if not unique:
        return SPEECH_SOURCE_TEMPLATE
    if len(unique) == 1:
        return unique.pop()
    return SPEECH_SOURCE_MIXED


def _with_speech_source(result: TaskResult, source: str) -> TaskResult:
    """Record ``speech_source`` on a TaskResult's metadata (in place)."""
    result.metadata["speech_source"] = source
    return result


# ENTITY_RES_REDESIGN Phase 7 (ambiguity follow-up MVP): when the top-1/top-2
# candidate score gap is below this threshold, the candidate block is
# annotated so the agent LLM asks a short clarifying question instead of
# guessing. Module constant on purpose (MVP, no settings seed); the value
# mirrors the area re-rank gap in deterministic_resolver.py.
_AMBIGUITY_SCORE_GAP = 0.05

# English-only per Directive 13 -- the LLM translates its own answer into
# the user's language.
_AMBIGUITY_ANNOTATION = (
    "Note: the top candidates have very close scores, so the request is ambiguous. "
    "Do not guess: ask the user a short clarifying question instead "
    "(for example, 'Did you mean <name 1> or <name 2>?') in the user's language."
)

# Exact-name hint: exactly one candidate carries the full name the user said
# (its friendly name or one alias; the most specific of several nested
# names). The LLM still picks; the hint replaces the ambiguity note.
# English-only per Directive 13.
_EXACT_NAME_ANNOTATION = (
    "Note: candidate {index} ({entity_id}) carries exactly the name the user said. "
    "Prefer it over candidates whose names only partly match; do not ask which one is meant "
    "unless the request clearly names another candidate."
)

# Aliases are shown per candidate, spoken ones first. Without them the LLM sees
# only the friendly name and rejects a candidate that was recalled by its alias.
_CANDIDATE_MAX_ALIASES = 5
_ALIAS_LABEL = "also called"
_ALIAS_ANNOTATION = (
    f"Names after '{_ALIAS_LABEL}' are further names of the same candidate, including common mishearings. "
    "Match the request against them exactly as you match it against the candidate's main name."
)

# Follow-up inversion: on the turn answering a pending clarifying question,
# tied candidates are resolved by the answer instead of re-asking. The
# pending question is interpolated as delimited, length-bounded data.
_CHOOSE_AND_ACT_ANNOTATION = (
    "The user is answering your clarifying question:\n{pending_question}\n"
    "Pick the candidate from the list that matches the answer and execute; "
    "do NOT ask again unless no candidate fits."
)

# Empty keyword recall, scoped per action (``ActionableAgent._entity_actions``).
# Every action needs a candidate (undeclared, or no entity-free action): the
# strict block -- no candidate, no action, ask instead. Some actions need one:
# the scoped block forbids only those and names the actions that stay allowed,
# so it never contradicts the prompt's output contract for them. No action
# needs one: nothing is injected. The executor-side candidate gate (empty
# set: every LLM entity_id rejected) applies in every case. English-only per
# Directive 13.
_NO_CANDIDATES_BLOCK = (
    "No matching devices were found for this request. "
    "Do NOT output a JSON action block. "
    "Ask the user a short clarifying question in natural language to find out which device they mean."
)
_NO_CANDIDATES_SCOPED_BLOCK = (
    "No matching devices were found for this request, so do not invent an 'entity_id'. "
    "Do NOT output a JSON action block for an action that needs a device ({entity_actions}): "
    "for such a request, ask the user a short clarifying question in natural language "
    "to find out which one they mean. "
    "These actions need no device and stay allowed -- follow the output format documented above: "
    "{entity_free_actions}."
)

# A reply that ends in "?" is a clarifying question. One that continues after
# the question ("Which calendar do you mean? Options: ...") still counts when
# the question leads the reply and the whole reply stays short; an earlier
# full sentence means an answer that merely contains a question mark.
_CLARIFICATION_MAX_CHARS = 400
_SENTENCE_END_RE = re.compile(r"[.!]\s")


def _is_clarifying_question(speech: str) -> bool:
    """Return True when ``speech`` asks the user something instead of answering."""
    text = speech.strip()
    if text.endswith("?"):
        return True
    head, mark, _tail = text.partition("?")
    return bool(mark) and len(text) <= _CLARIFICATION_MAX_CHARS and not _SENTENCE_END_RE.search(head)


# Non-empty recall for an agent whose actions need no candidate (timer, lists,
# calendar: ``entity_actions`` declared empty). The recalled entities are
# optional context: the closed-contract "none fits -> ask" instruction would
# make the LLM ask which calendar/list the user means instead of emitting the
# entity-free action its own prompt requires. English-only per Directive 13.
_OPTIONAL_CANDIDATES_NOTE = (
    "No action in your prompt requires choosing one of these entities. "
    "Follow the output format documented above and always output the JSON action block when an action is "
    "determinable. Fill the 'entity' field only when the user names one of these entities (copy its "
    "entity_id or friendly name verbatim); otherwise omit it. "
    "NEVER ask the user to pick from this list and NEVER answer with this list instead of the JSON action block."
)

# Agent-side keyword recall (ENTITY_RESOLUTION_REWORK): domains with at most
# this many visible entities skip filtering -- the whole visible list is
# injected. Larger domains are token-filtered down to the top N.
_KEYWORD_RECALL_MAX_INJECT = 15
_KEYWORD_RECALL_TOP_N = 12
# Recall entries appended from ``TaskContext.last_entities`` when no
# candidate carries name evidence ("turn it off").
_KEYWORD_RECALL_LAST_ENTITIES = 3

# Registry entity categories recall skips unless the entity's full name is
# spoken (LED rings, firmware switches, signal sensors).
_RECALL_SKIPPED_ENTITY_CATEGORIES = frozenset({"config", "diagnostic"})
_UNAVAILABLE_STATE = "unavailable"

# Recall score: per-field-class hit counts
# ``(name_hits, fuzzy_name_hits, identity_hits, area_hits)``.
RecallScore = tuple[int, int, int, int]
_ZERO_RECALL_SCORE: RecallScore = (0, 0, 0, 0)


def _record_spoken_choices(metadata: dict, speech: str, recalled: list[tuple[Any, RecallScore]]) -> None:
    """Carry visible labels to mediation without exporting the recall pool."""
    choices = spoken_choices(speech, (getattr(entry, "friendly_name", "") for entry, _ in recalled))
    if choices:
        metadata["followup_choices"] = list(choices)


def _recall_query_tokens(task: DispatchTask) -> set[str]:
    """Folded recall tokens: the task description, plus the previous user turn while a question is pending.

    The previous user turn joins only on the turn that answers a pending
    clarifying question ("the ceiling one" after "Kitchen on?"). Otherwise it
    would pull the previous request's devices into an unrelated new one
    ("Esstisch on" after "Ambiente on"); anaphora ("turn it off") is served
    by ``TaskContext.last_entities`` instead.
    """
    terms = [task.description] if task.description else []
    context = task.context
    if context is not None and context.pending_question and context.conversation_turns:
        for turn in reversed(context.conversation_turns):
            if turn.get("role") == "user" and turn.get("content"):
                terms.append(turn["content"])
                break
    query_tokens: set[str] = set()
    for term in terms:
        query_tokens.update(normalize_tokenize(term))
    return query_tokens


def _exact_name_tokens(entry: Any, query_tokens: set[str]) -> frozenset[str] | None:
    """Tokens of the longest friendly name or alias of ``entry`` spoken in full, else None."""
    best: frozenset[str] | None = None
    sources = [getattr(entry, "friendly_name", "") or ""]
    sources.extend(getattr(entry, "aliases", None) or [])
    for src in sources:
        tokens = normalize_tokenize(src)
        if tokens and tokens <= query_tokens and (best is None or len(tokens) > len(best)):
            best = frozenset(tokens)
    return best


def _exact_name_candidate(recalled: list[tuple[Any, RecallScore]], query_tokens: set[str]) -> tuple[int, Any] | None:
    """``(list index, entry)`` of the single candidate named exactly, else None.

    Candidates whose full name is spoken compete; a name nested in a longer
    spoken name ("Kitchen" inside "Kitchen Socket 1") yields to it. Two
    distinct or identical full names leave no single exact candidate.
    """
    matches = [
        (index, entry, tokens)
        for index, (entry, _hits) in enumerate(recalled, start=1)
        if (tokens := _exact_name_tokens(entry, query_tokens)) is not None
    ]
    maximal = [match for match in matches if not any(match[2] < other[2] for other in matches)]
    if len(maximal) != 1:
        return None
    return maximal[0][0], maximal[0][1]


def _candidate_aliases(entry: Any, friendly_name: str, query_tokens: set[str]) -> list[str]:
    """Sanitized, bounded aliases of ``entry`` for its candidate line, spoken ones first.

    Aliases that only repeat the friendly name or another alias are left out.
    """
    seen = {friendly_name.casefold()}
    aliases: list[str] = []
    for raw in getattr(entry, "aliases", None) or []:
        alias = sanitize_untrusted_text(raw, UNTRUSTED_NAME_MAX_CHARS)
        if alias and alias.casefold() not in seen:
            seen.add(alias.casefold())
            aliases.append(alias)
    aliases.sort(key=lambda alias: query_tokens.isdisjoint(normalize_tokenize(alias)))
    return aliases[:_CANDIDATE_MAX_ALIASES]


def _is_unavailable(entry: Any) -> bool:
    return getattr(entry, "state", None) == _UNAVAILABLE_STATE


def _drop_outranked_unavailable(scored: list[tuple[Any, RecallScore]]) -> list[tuple[Any, RecallScore]]:
    """Drop unavailable candidates an available candidate with name evidence outranks or ties.

    Unreachable hardware (a satellite LED ring sharing the room name) must
    not join a multi-device request. An unavailable entity that ranks above
    every available name match (the user named it) stays, so the executor
    can report it as unreachable.
    """
    available_named = [hits for entry, hits in scored if (hits[0] or hits[1]) and not _is_unavailable(entry)]
    if not available_named:
        return scored
    best = max(available_named)
    return [pair for pair in scored if not _is_unavailable(pair[0]) or pair[1] > best]


def _recall_is_ambiguous(
    scored: list[tuple[Any, tuple[int, ...]]],
    preferred_area_id: str | None = None,
) -> bool:
    """True when the two best recall score tuples tie.

    Scores are per-field-class int hit counts
    ``(name, fuzzy_name, identity, area)`` (any tuple length works);
    with int tuple scores the ``< _AMBIGUITY_SCORE_GAP`` semantics reduce
    to tuple equality, so ``_AMBIGUITY_SCORE_GAP`` is kept for documentation
    (it mirrors the area re-rank gap in deterministic_resolver.py) and no
    fractional scores are introduced.

    Satellite-area tie-break ("here" / "this room"): when exactly one of
    the tied top candidates sits in the satellite's area
    (``preferred_area_id``), the tie is resolved by that area and the
    recall is not ambiguous.
    """
    if len(scored) < 2:
        return False
    hits = sorted((hit_counts for _entry, hit_counts in scored), reverse=True)
    if not any(hits[0]):
        return False
    if hits[0] != hits[1]:
        return False
    if preferred_area_id:
        top = hits[0]
        in_area = [
            entry for entry, hit_counts in scored if hit_counts == top and _entry_area(entry) == preferred_area_id
        ]
        if len(in_area) == 1:
            return False
    return True


def _entry_area(entry: Any) -> str | None:
    return getattr(entry, "area", None) or None


class ActionableAgent(BaseAgent):
    """Base for domain agents that parse actions from LLM output and execute via HA.

    Subclasses must define:
        - agent_card (property)
        - _prompt_name (str): name of the prompt file (e.g., "light")
        - _do_execute(): async method that delegates to the domain-specific executor

    Entity-candidate declaration (set via ``@agent(entity_actions=...,
    entity_free_actions=...)``, normally the executor's ``ENTITY_ACTIONS`` /
    ``ENTITY_FREE_ACTIONS`` tables): ``_entity_actions`` are the actions that
    act on one recalled entity candidate, ``_entity_free_actions`` the ones
    that run without one. ``None`` (the default) means undeclared: every
    action needs a candidate. On an empty keyword recall the prompt gets the
    strict "ask, no JSON action" block when every action needs a candidate,
    a scoped block that forbids only ``_entity_actions`` and names the
    allowed ``_entity_free_actions`` when some do, and nothing when none do.
    The executor-side candidate gate is identical in every case.
    """

    _prompt_name: str = ""
    _clarify_on_not_found: bool = True
    _allowed_domains: frozenset[str] | None = None
    _supports_conditions: bool = False
    _entity_actions: frozenset[str] | None = None
    _entity_free_actions: frozenset[str] = frozenset()

    def __init__(self, ha_client=None, entity_index=None, entity_matcher=None) -> None:
        super().__init__(ha_client=ha_client, entity_index=entity_index)
        self._entity_matcher = entity_matcher

    def _get_current_task(self) -> DispatchTask | None:
        return _current_task_var.get()

    def _get_current_task_context(self) -> TaskContext | None:
        return _current_task_context_var.get()

    async def _recall_keyword_candidates(self, task: DispatchTask) -> list[tuple[Any, RecallScore]]:
        """Keyword/token entity recall over the agent's visible entities.

        ENTITY_RESOLUTION_REWORK: agent-side recall replaces both the
        orchestrator's ingress matcher pass and embedding-based entity
        recall. Each visible entry is scored per field class by normalized
        token overlap against the recall query (:func:`_recall_query_tokens`:
        the task description, plus the previous user turn only while a
        clarifying question is pending), with compound containment (an
        entity token >= ``app.entity.tokens.COMPOUND_MIN_TOKEN_LEN`` chars
        contained in a query token counts as a hit) so German compounds
        match their parts. The score is a ``(name_hits, fuzzy_name_hits,
        identity_hits, area_hits)`` tuple so name/alias evidence outranks
        area-token evidence. The name class gets a +1 exact-name bonus when
        every token of the friendly name (or of one alias) appears verbatim
        in the query, so an explicitly named entity outranks partial name
        overlaps ("Küche" beats "Küche Steckdose 1" for the query "Küche
        ausschalten"); identical names both receive the bonus and stay
        tied. A name token without an exact or compound hit may score a
        fuzzy name hit (speech-to-text misspellings, see
        :class:`app.entity.tokens.FuzzyTokenMatcher`), which ranks below
        every exact name hit. Single-digit entity_id tokens score no
        identity hit (``entry_field_tokens``).

        Filters: entities with registry ``entity_category`` ``config`` or
        ``diagnostic`` are skipped unless their full name is spoken, and
        ``unavailable`` entities are dropped when an available candidate
        with name evidence outranks or ties them
        (:func:`_drop_outranked_unavailable`).

        Small domains (<= ``_KEYWORD_RECALL_MAX_INJECT`` visible entities)
        skip filtering: the whole remaining list is returned, sorted by the
        score tuple. Larger domains return the top ``_KEYWORD_RECALL_TOP_N``
        entries with at least one hit in any class (pure area queries must
        stay recallable). When no candidate carries name evidence, the
        visible ``TaskContext.last_entities`` (anaphora: "turn it off") are
        appended with a zero score.

        Returns a list of ``(entry, (name_hits, fuzzy_name_hits,
        identity_hits, area_hits))`` tuples.
        """
        if self._entity_index is None:
            return []
        agent_id = self.agent_card.agent_id
        entries = await self._entity_index.list_entries_async(domains=self._allowed_domains)
        visible = await filter_visible_results(agent_id, entries, self._entity_index)
        if not visible:
            return []
        # Publish the per-request visible-entries snapshot so the post-LLM
        # executor validation reuses it instead of re-listing the index
        # (previously published by _resolve_relevant_entities).
        set_request_visible_entries(self._allowed_domains, agent_id, visible)
        playback = None
        if agent_id in {"media-agent", "music-agent"}:
            playback = await satellite_playback_defaults(
                task.context, self._ha_client, visible, agent_id, self._entity_index
            )
            request_playback.set(playback)

        query_tokens = _recall_query_tokens(task)
        fuzzy = FuzzyTokenMatcher(query_tokens)

        def _hits(entry: Any, exact_name: bool) -> RecallScore:
            name_tokens, identity_tokens, area_tokens = entry_field_tokens(entry)
            name_hits = 0
            fuzzy_hits = 0
            for token in name_tokens:
                if token_in_query(token, query_tokens):
                    name_hits += 1
                elif fuzzy.matches(token):
                    fuzzy_hits += 1
            identity_hits = sum(1 for token in identity_tokens if token_in_query(token, query_tokens))
            area_hits = sum(1 for token in area_tokens if token_in_query(token, query_tokens))
            if exact_name:
                name_hits += 1
            return name_hits, fuzzy_hits, identity_hits, area_hits

        # Satellite area ("here" / "this room"): entities in the area the
        # user is speaking from win ties and stay recallable in large
        # domains even without a token hit.
        satellite_area_id = task.context.area_id if task.context else None

        def _in_satellite_area(entry: Any) -> bool:
            return bool(satellite_area_id) and _entry_area(entry) == satellite_area_id

        def _sort_key(pair: tuple[Any, RecallScore]) -> tuple[int, int, int, int, int, int]:
            name_hits, fuzzy_hits, identity_hits, area_hits = pair[1]
            # Ties: satellite area first, then shorter name -- the LLM makes the final decision.
            return (
                -name_hits,
                -fuzzy_hits,
                -identity_hits,
                -area_hits,
                0 if _in_satellite_area(pair[0]) else 1,
                len(getattr(pair[0], "friendly_name", "") or ""),
            )

        scored: list[tuple[Any, RecallScore]] = []
        for entry in visible:
            exact_name = _exact_name_tokens(entry, query_tokens) is not None
            if getattr(entry, "entity_category", None) in _RECALL_SKIPPED_ENTITY_CATEGORIES and not exact_name:
                continue
            scored.append((entry, _hits(entry, exact_name)))
        scored = _drop_outranked_unavailable(scored)
        if agent_id == "music-agent":
            music = _request_music_facts.get() or _MusicFacts()
            music.areas = await self._music_area_labels(scored)
            music.mirrors = await music_player_mirrors(self._ha_client, visible)

        if len(visible) <= _KEYWORD_RECALL_MAX_INJECT:
            scored.sort(key=_sort_key)
            return scored

        ranked = [pair for pair in scored if any(pair[1]) or _in_satellite_area(pair[0])]
        ranked.sort(key=_sort_key)
        recalled = ranked[:_KEYWORD_RECALL_TOP_N]
        if agent_id in {"music-agent", "media-agent"}:
            keep = preferred_player_ids([entry for entry, _ in scored])
            if playback:
                keep.update(playback.local_candidates)
            if agent_id == "music-agent":
                # Floor and room group names need not occur in any player's name or area tokens.
                keep.update(music.areas)
                # An unscoped track question can also refer to a native player.
                keep.update(entry.entity_id for entry, _ in scored if entry.state == "playing")
                # A named or playing group may include idle followers outside the recall limit.
                selected = keep.union(entry.entity_id for entry, _ in recalled)
                keep.update(player for player, source in music.mirrors.items() if source in selected)
                selected.update(keep)
                for entry, _ in scored:
                    if entry.entity_id in selected:
                        keep.update(getattr(entry, "group_members", ()))
            keep.difference_update(entry.entity_id for entry, _ in recalled)
            recalled.extend(pair for pair in scored if pair[0].entity_id in keep)
        return self._with_last_entities(task, recalled, visible)

    async def _music_area_labels(self, scored: list[tuple[Any, RecallScore]]) -> dict[str, str]:
        """Keep visible Music Assistant players on named floors or in labelled areas recallable."""
        cached = getattr(self._ha_client, "cached_music_areas", None)
        if not callable(cached):
            return {}
        players = [
            entry for entry, _ in scored if _entry_area(entry) and self._is_music_assistant_player(entry.entity_id)
        ]
        if not players:
            return {}
        try:
            areas = cached()
            if areas is None:
                await self._ha_client.get_area_registry()
                areas = cached()
        except Exception:
            logger.debug("Music area registry unavailable", exc_info=True)
            return {}
        if not isinstance(areas, dict):
            return {}
        labels = {}
        for entry in players:
            floor, groups = areas.get(_entry_area(entry), ("", ()))
            facts = []
            if floor:
                facts.append(f"floor: {sanitize_untrusted_text(floor, UNTRUSTED_NAME_MAX_CHARS)}")
            if groups:
                names = (sanitize_untrusted_text(name, UNTRUSTED_NAME_MAX_CHARS) for name in groups)
                facts.append(f"room groups: {', '.join(names)}")
            if facts:
                labels[entry.entity_id] = ", ".join(facts)
        return labels

    def _is_music_assistant_player(self, entity_id: str) -> bool:
        platform = getattr(self._ha_client, "cached_entity_platform", None)
        return callable(platform) and platform(entity_id) == "music_assistant"

    def _music_group_labels(self, recalled: list[tuple[Any, RecallScore]]) -> dict[str, str]:
        """Describe a group only when all its members are visible Music Assistant candidates."""
        candidates = {entry.entity_id for entry, _ in recalled}
        groups: set[tuple[str, ...]] = set()
        for entry, _ in recalled:
            members = getattr(entry, "group_members", ())
            if len(members) > 1 and entry.entity_id in members and self._is_music_assistant_player(entry.entity_id):
                groups.add(tuple(members))

        # HA updates one player at a time. Avoid inferring a leader from conflicting reports.
        labels: dict[str, str] = {}
        seen: set[str] = set()
        conflicts: set[str] = set()
        for group in groups:
            conflicts.update(seen.intersection(group))
            seen.update(group)
        for group in groups:
            present = {eid for eid in group if eid in candidates and self._is_music_assistant_player(eid)}
            if len(present) != len(group) or not conflicts.isdisjoint(group):
                labels.update(dict.fromkeys(present, "group details unavailable"))
                continue
            leader, *followers = group
            labels[leader] = f"group leader, followers: {', '.join(followers)}"
            for follower in followers:
                labels[follower] = f"follows {leader}"
        return labels

    @staticmethod
    def _with_last_entities(
        task: DispatchTask, recalled: list[tuple[Any, RecallScore]], visible: list[Any]
    ) -> list[tuple[Any, RecallScore]]:
        """Append the visible recently controlled entities when no candidate has name evidence.

        Anaphora ("turn it off") names no device; the recently controlled
        entities (``TaskContext.last_entities``, most recent first) then
        join the candidate list with a zero score instead of an empty recall.
        """
        context = task.context
        if context is None or not context.last_entities:
            return recalled
        if any(hits[0] or hits[1] for _entry, hits in recalled):
            return recalled
        present = {getattr(entry, "entity_id", None) for entry, _hits in recalled}
        by_id = {getattr(entry, "entity_id", None): entry for entry in visible}
        result = list(recalled)
        for last in context.last_entities[:_KEYWORD_RECALL_LAST_ENTITIES]:
            entry = by_id.get(last.entity_id)
            if entry is not None and last.entity_id not in present:
                result.append((entry, _ZERO_RECALL_SCORE))
                present.add(last.entity_id)
        return result

    def _no_candidates_context(self) -> str | None:
        """Prompt context for an empty keyword recall, scoped by action declaration.

        Undeclared agents and agents without entity-free actions get the
        strict block (ask which device, no JSON action). Agents with both
        kinds get the scoped block: entity actions are forbidden, the
        entity-free ones stay allowed under the prompt's own output format.
        Agents without entity actions get nothing -- no instruction may
        contradict the JSON contract their prompt requires.
        """
        entity_actions = self._entity_actions
        if entity_actions is None:
            return _NO_CANDIDATES_BLOCK
        if not entity_actions:
            return None
        if not self._entity_free_actions:
            return _NO_CANDIDATES_BLOCK
        return _NO_CANDIDATES_SCOPED_BLOCK.format(
            entity_actions=", ".join(sorted(entity_actions)),
            entity_free_actions=", ".join(sorted(self._entity_free_actions)),
        )

    async def _build_query_candidate_context(
        self, task: DispatchTask
    ) -> tuple[str | None, list[tuple[Any, RecallScore]]]:
        """Build the closed-contract candidate block from keyword recall.

        Returns ``(block, scored_candidates)``. The block lists candidates
        as ``entity_id -- friendly_name (state)``, followed by the entity's
        aliases if it has any; the LLM must emit the ``entity_id`` field
        verbatim from this list (an id outside the list is rejected
        fail-closed by the executor, without a matcher re-run).
        An empty recall yields :meth:`_no_candidates_context`.
        """
        # Keep recall and rendering on the same per-task registry snapshot.
        facts = _MusicFacts()
        token = _request_music_facts.set(facts)
        try:
            recalled = await self._recall_keyword_candidates(task)
        finally:
            _request_music_facts.reset(token)
        playback = request_playback.get()
        if playback and playback.assistant_control:
            recalled.append((playback.assistant_control, (0, 0, 0, 0)))

        if not recalled:
            return self._no_candidates_context(), []

        # Friendly names, aliases and states are untrusted (anyone who can
        # rename a device or set a text state controls them): delimited and
        # bounded.
        query_tokens = _recall_query_tokens(task)
        has_aliases = False
        candidate_lines = []
        music = self.agent_card.agent_id == "music-agent"
        group_labels = self._music_group_labels(recalled) if music else {}
        candidate_ids = {entry.entity_id for entry, _ in recalled} if facts.mirrors else set()
        for idx, (entry, _hits) in enumerate(recalled, start=1):
            entity_id = getattr(entry, "entity_id", "") or ""
            friendly_name = sanitize_untrusted_text(
                getattr(entry, "friendly_name", "") or entity_id, UNTRUSTED_NAME_MAX_CHARS
            )
            state = sanitize_untrusted_text(getattr(entry, "state", None) or "-", UNTRUSTED_STATE_MAX_CHARS)
            label = playback.labels.get(entity_id) if playback else None
            if music and not playback and self._is_music_assistant_player(entity_id):
                label = "Music Assistant"
            source = facts.mirrors.get(entity_id)
            if source in candidate_ids and "mirror of " not in (label or ""):
                label = f"{label or 'Music Assistant'}, mirror of {source}"
            if entity_id in group_labels:
                label = f"{label}, {group_labels[entity_id]}"
            suffix = f" [{label}]" if label else ""
            aliases = _candidate_aliases(entry, friendly_name, query_tokens)
            if aliases:
                has_aliases = True
                suffix = f" [{_ALIAS_LABEL}: {', '.join(aliases)}]{suffix}"
            if music and _entry_area(entry) and entity_id.startswith("media_player."):
                area = getattr(entry, "area_name", None) or _entry_area(entry)
                location = f"area: {sanitize_untrusted_text(area, UNTRUSTED_NAME_MAX_CHARS)}"
                if not playback and task.context and task.context.area_id == _entry_area(entry):
                    location += ", in this room"
                if entity_id in facts.areas:
                    location += f", {facts.areas[entity_id]}"
                suffix += f" [{location}]"
            candidate_lines.append(f"{idx}. {entity_id} — {friendly_name} ({state}){suffix}")
        # An agent that declares no entity-requiring action treats the recall
        # as optional context, not as a closed contract (see
        # ``_OPTIONAL_CANDIDATES_NOTE``).
        optional_candidates = self._entity_actions is not None and not self._entity_actions
        header = (
            "Available entities (optional context):"
            if optional_candidates
            else "Candidate entities (choose from this list only):"
        )
        lines = [header, wrap_untrusted_data("\n".join(candidate_lines))]
        lines.append(UNTRUSTED_DATA_NOTE)
        if has_aliases:
            lines.append(_ALIAS_ANNOTATION)
        lines.append("")
        if optional_candidates:
            lines.append(_OPTIONAL_CANDIDATES_NOTE)
            return "\n".join(lines), recalled
        lines.append(
            "You MUST emit the 'entity_id' field verbatim from this candidate list in the JSON action block. "
            "An entity_id that is not in this list is rejected and the action will not run. "
            "If none of the candidates fits the user's request, do NOT output a JSON action block: "
            "ask a short clarifying question in natural language instead."
        )
        # Exact-name hint: one candidate carries exactly the spoken name.
        # The LLM still decides; the hint replaces the ambiguity note.
        exact = _exact_name_candidate(recalled, query_tokens)
        if exact is not None:
            index, exact_entry = exact
            lines.append("")
            lines.append(
                _EXACT_NAME_ANNOTATION.format(index=index, entity_id=getattr(exact_entry, "entity_id", "") or "")
            )
        # Phase 7: ambiguous top-1/top-2 gap -> ask, don't guess. The
        # clarifying question rides the existing voice_followup round-trip;
        # the deterministic *_ambiguous executor speech stays as fallback.
        # Follow-up inversion: when this turn answers a pending clarifying
        # question, tied candidates are resolved by the answer instead of
        # re-asking (composition contract: ambiguity is computed once here).
        context = task.context
        if _recall_is_ambiguous(recalled, context.area_id if context else None):
            if context is not None and context.is_followup and context.pending_question:
                lines.append("")
                pending = wrap_untrusted_data(
                    sanitize_untrusted_text(context.pending_question, UNTRUSTED_TEXT_MAX_CHARS)
                )
                lines.append(_CHOOSE_AND_ACT_ANNOTATION.format(pending_question=pending))
            elif exact is None:
                lines.append("")
                lines.append(_AMBIGUITY_ANNOTATION)
        if playback:
            lines.append(await self._load_prompt_async("satellite_playback"))
            lines.append("Voice volume: separate" if playback.separate_volume else "Voice volume: shared")
        hints = preference_hints(self.agent_card.agent_id, [entry for entry, _ in recalled])
        if hints:
            lines.append(await self._load_prompt_async("preference_hints"))
            lines.append(hints)
        return "\n".join(lines), recalled

    def _build_last_entities_context(self, task: DispatchTask) -> str | None:
        """Build a compact anaphora recency-hint block from the task context.

        ENTITY_RES_REDESIGN Phase 6: ``TaskContext.last_entities`` carries
        the entities acted on in recent turns (ids + names, no states),
        most recent first. The block is a HINT for follow-up references
        ("turn it off") only -- an explicitly named device always wins via
        the candidate block and deterministic-first resolution, and any id
        the LLM echoes from this list is re-validated before execution by
        the same fail-closed gate as a candidate pick (domain + index
        existence + visibility, Phase 5).
        """
        context = task.context
        if not context or not context.last_entities:
            return None
        entity_lines = []
        for idx, entry in enumerate(context.last_entities[:3], start=1):
            name = sanitize_untrusted_text(entry.friendly_name or entry.entity_id, UNTRUSTED_NAME_MAX_CHARS)
            entity_lines.append(f"{idx}. {name} ({entry.entity_id})")
        lines = [
            "Recently controlled entities (most recent first; use these ONLY for follow-up references "
            'like "it", "that one", or "the same device"):',
            wrap_untrusted_data("\n".join(entity_lines)),
        ]
        lines.append("")
        lines.append(
            "When the user explicitly names a device, resolve THAT name instead (candidate list above) -- "
            "an explicit mention always wins over recency. You may emit an entity_id from this list in the "
            "'entity_id' field; it will be validated before execution."
        )
        return "\n".join(lines)

    async def _candidate_context_or_none(
        self, task: DispatchTask
    ) -> tuple[str | None, list[tuple[Any, RecallScore]] | None]:
        """Failure-contained wrapper around ``_build_query_candidate_context``.

        Returns ``(block, scored_candidates)``; ``(None, None)`` when the
        recall failed -- a failing recall must never abort the turn.
        """
        try:
            return await self._build_query_candidate_context(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Query candidate injection failed for %s", self.agent_card.agent_id, exc_info=True)
            return None, None

    async def _do_execute(self, action, ha_client, entity_index, entity_matcher, *, agent_id, span_collector=None):
        """Execute the parsed action. Subclasses must override."""
        raise NotImplementedError

    async def _generate_not_found_speech(self, entity_query: str, task: DispatchTask, span_collector=None) -> str:
        """Ask the LLM to generate a language-appropriate clarifying question when an entity is not found.

        Falls back to the deterministic localized template when the LLM
        call fails or returns empty, so the turn never dies on an LLM
        error.
        """
        language = (task.context.language if task.context else None) or "en"
        try:
            # Prompt load inside the try: a cold cache miss is read off the
            # event loop and a missing file degrades to the template.
            system_prompt = _render_prompt_template(
                await self._load_prompt_async("entity_not_found"), language=language_code_to_name(language)
            )
            entity_label = sanitize_untrusted_text(entity_query, UNTRUSTED_NAME_MAX_CHARS)
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"The user asked: {self._wrap_user_input(task.description)}\n"
                        f'No device named "{entity_label}" was found. '
                        "Generate a brief clarifying question asking the user to specify which device they mean."
                    ),
                },
            ]
            result = await self._call_llm(messages, span_collector=span_collector)
            return result.strip() if result and result.strip() else _not_found_speech(entity_query, language)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Not-found clarification LLM call failed", exc_info=True)
            return _not_found_speech(entity_query, language)

    async def _execute_parsed_action(
        self,
        action: dict,
        task: DispatchTask,
        agent_id: str,
        span_collector=None,
    ) -> dict:
        """Execute one parsed action dict inside its own ``ha_action`` span.

        Wraps :meth:`_do_execute` with the same span metadata as the
        former inline path and applies the not-found clarification
        substitution to the executor result. Exceptions propagate -- the
        caller decides whether to abort the turn (single action) or
        degrade to a per-action error result (multi-action turn).
        """
        records_token, verify_records = start_verify_records()
        try:
            if span_collector:
                async with span_collector.start_span("ha_action", agent_id=agent_id) as span:
                    result = await self._do_execute(
                        action,
                        self._ha_client,
                        self._entity_index,
                        self._entity_matcher,
                        agent_id=agent_id,
                        span_collector=span_collector,
                    )
                    result = self._apply_verification_outcome(action, result, verify_records)
                    result, confirmation_rejected = await self._apply_confirmation(action, result, verify_records)
                    span["metadata"]["action"] = action.get("action")
                    span["metadata"]["entity"] = action.get("entity")
                    # The model's entity can be a room or a free-form alias. Only
                    # the executor knows the resolved target, including remote players.
                    command = result.get("executed_command")
                    target = command.get("entity_id") if isinstance(command, dict) else None
                    target = target or result.get("entity_id")
                    if isinstance(target, str) and target and not result.get("approval"):
                        span["metadata"]["entity_id"] = target
                        if result.get("noop"):
                            span["metadata"]["noop"] = True
                    span["metadata"]["success"] = result.get("success")
                    span["metadata"]["action_params"] = redact_sensitive_values(
                        {k: v for k, v in action.items() if k not in ("action", "entity", "confirmation")}
                    )
                    span["metadata"]["result_speech"] = (result.get("speech") or "")[:500]
                    span["metadata"]["speech_source"] = result["speech_source"]
                    if action.get("confirmation") is not None:
                        span["metadata"]["confirmation"] = _trace_confirmation(action.get("confirmation"), action)
                    if confirmation_rejected:
                        span["metadata"]["confirmation_rejected_reason"] = confirmation_rejected
                    if verify_records:
                        span["metadata"]["verify_outcome"] = verify_records[-1]["outcome"]
                    if result.get("approval"):
                        span["metadata"]["approval"] = result["approval"]
            else:
                result = await self._do_execute(
                    action,
                    self._ha_client,
                    self._entity_index,
                    self._entity_matcher,
                    agent_id=agent_id,
                    span_collector=span_collector,
                )
                result = self._apply_verification_outcome(action, result, verify_records)
                result, _rejected = await self._apply_confirmation(action, result, verify_records)
        finally:
            reset_verify_records(records_token)

        # Entity not found: replace the executor's generic English
        # speech with an LLM-generated clarifying question (with a
        # deterministic localized fallback when the LLM call fails).
        # LOW-15: skip the generic clarification when the resolver already produced a
        # targeted disambiguation speech ("Multiple entities match ..."), signalled by a
        # resolution_path ending in "_ambiguous". Otherwise the deterministic message would
        # be overwritten by a vague "which device did you mean?" question.
        resolution_path = (result.get("metadata") or {}).get("resolution_path") or ""
        if (
            self._clarify_on_not_found
            and not result.get("success")
            and result.get("entity_id") is None
            and not result.get("error")
            and not resolution_path.endswith("_ambiguous")
        ):
            entity_query = action.get("entity", "")
            speech = await self._generate_not_found_speech(entity_query, task, span_collector)
            language = (task.context.language if task.context else None) or "en"
            deterministic = speech == _not_found_speech(entity_query, language)
            result = {
                **result,
                "speech": speech,
                "speech_source": SPEECH_SOURCE_TEMPLATE if deterministic else SPEECH_SOURCE_LLM,
            }
        return result

    @staticmethod
    def _apply_verification_outcome(action: dict, result: dict, verify_records: list[dict]) -> dict:
        """Hedge a successful result whose new state was not confirmed.

        ``call_service_with_verification`` records one outcome per service
        call. An ``unverified`` outcome of an action with an expected target
        state (nothing observed, or still the
        pre-call state after the verify window -- common for Zigbee and
        cloud devices that report late) is not a failure, but the plain
        confirmation must not be spoken and the result must not enter the
        action cache.
        """
        if not result.get("success") or not verify_records:
            return result
        entity_id = result.get("entity_id")
        relevant = _relevant_verify_records(result, verify_records)
        last = relevant[-1] if relevant else None
        # Only actions with a deterministic target are hedged: toggles and
        # attribute-only actions (fan speed, volume) often change no state.
        if last is None or last.get("outcome") != VERIFY_UNVERIFIED or not last.get("expected_state"):
            return result
        metadata = dict(result.get("metadata") or {})
        friendly_name = metadata.get("top_friendly_name") or action.get("entity") or entity_id or "the device"
        metadata["verify_outcome"] = VERIFY_UNVERIFIED
        return {
            **result,
            "speech": unverified_speech(str(friendly_name)),
            "cacheable": False,
            "metadata": metadata,
        }

    @staticmethod
    def _confirmation_gate(action: dict, result: dict, verify_records: list[dict]) -> str | None:
        """Rejection code when the execution state forbids a confirmation, else ``None``.

        A confirmation is spoken only for a successful, state-changing,
        non-toggle action whose last verification record for the result's
        entity reached the target state.
        """
        if (
            not result.get("success")
            or result.get("noop")
            or result.get("error")
            or result.get("directive")
            or result.get("voice_followup")
        ):
            return "not_success"
        # A toggle's target state is unknown when the LLM writes the sentence.
        if "toggle" in str(action.get("action") or "").lower():
            return "toggle"
        relevant = _relevant_verify_records(result, verify_records)
        if not relevant:
            return "no_record"
        if relevant[-1].get("outcome") != VERIFY_REACHED:
            return "not_reached"
        return None

    async def _confirmation_friendly_name(self, action: dict, result: dict) -> str | None:
        """Device name a confirmation may quote: resolver metadata, index entry, or the LLM label."""
        metadata = result.get("metadata") or {}
        name = metadata.get("top_friendly_name") or metadata.get("friendly_name")
        if isinstance(name, str) and name:
            return name
        entity_id = result.get("entity_id")
        getter = getattr(self._entity_index, "get_by_id_async", None) if self._entity_index is not None else None
        if entity_id and getter is not None:
            try:
                entry = getter(entity_id)
                entry = await entry if _inspect.isawaitable(entry) else None
                name = getattr(entry, "friendly_name", None)
                if isinstance(name, str) and name:
                    return name
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Friendly-name lookup for confirmation failed: %s", entity_id, exc_info=True)
        entity = action.get("entity")
        return entity if isinstance(entity, str) and entity else None

    async def _apply_confirmation(
        self, action: dict, result: dict, verify_records: list[dict]
    ) -> tuple[dict, str | None]:
        """Speak the action's ``confirmation`` sentence when execution was verified.

        Returns ``(result, rejected_reason)``. The result always carries
        ``speech_source`` (``confirmation`` when substituted, else
        ``template``); ``rejected_reason`` is set only when a confirmation was
        present but not spoken.
        """
        raw = action.get("confirmation")
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return {**result, "speech_source": SPEECH_SOURCE_TEMPLATE}, None
        reason = self._confirmation_gate(action, result, verify_records)
        text: str | None = None
        if reason is None:
            friendly_name = await self._confirmation_friendly_name(action, result)
            text, reason = _plausible_confirmation(raw, action, friendly_name)
        if reason is not None or not text:
            return {**result, "speech_source": SPEECH_SOURCE_TEMPLATE}, reason or "invalid_text"
        return {**result, "speech": text, "speech_source": SPEECH_SOURCE_CONFIRMATION}, None

    @staticmethod
    def _executor_metadata(result: dict, *, agent_id: str | None = None, action: str | None = None) -> dict:
        """Reserve visual_response for validated single-action results from the executor."""
        metadata = dict(result.get("metadata") or {})
        metadata.pop("visual_response", None)
        if (
            agent_id == "climate-agent"
            and action == "query_weather_forecast"
            and result.get("success") is True
            and result.get("visual_response") is not None
            and not (
                result.get("voice_followup") or result.get("error") or result.get("directive") or result.get("noop")
            )
            and metadata.get("verify_outcome") != VERIFY_UNVERIFIED
        ):
            visual = parse_visual_response(result["visual_response"])
            if visual is not None and visual.entity_id == result.get("entity_id"):
                metadata["visual_response"] = visual.model_dump(mode="json")
        return metadata

    @staticmethod
    def _action_executed_from_result(
        action: dict,
        result: dict,
        entity_ids: list[str] | None = None,
        multi_action: bool = False,
    ) -> ActionExecuted:
        """Build the :class:`ActionExecuted` model for one executor result.

        P1-5: forwards the action's structured parameters (brightness,
        color_temp, transition, ...) as ``service_data`` so the
        orchestrator can persist them on the response cache entry and
        replay the exact same call on the next hit. Executors may
        optionally override this by returning ``service_data`` on the
        result dict.
        """
        return ActionExecuted(
            action=action.get("action", ""),
            entity_id=result.get("entity_id") or "",
            success=result.get("success", False),
            new_state=result.get("new_state"),
            cacheable=result.get("cacheable", True),
            noop=result.get("noop", False),
            service_data=(
                result.get("service_data")
                if isinstance(result.get("service_data"), dict)
                else (action.get("parameters") or {})
            ),
            executed_command=(
                ExecutedCommand.model_validate(result["executed_command"])
                if isinstance(result.get("executed_command"), dict)
                else None
            ),
            entity_ids=entity_ids or [],
            multi_action=multi_action,
        )

    @staticmethod
    def _result_requests_voice_followup(result: dict) -> bool:
        """FOLLOW_UP_QUESTION heuristic for a single executor result.

        True when the result requests a voice follow-up: either the
        executor set the flag itself, or the result is a not-found
        clarifying question -- the LLM/deterministic localized
        clarification (speech ends with "?") or the targeted
        deterministic disambiguation (``_ambiguous``, no "?").
        """
        resolution_path = (result.get("metadata") or {}).get("resolution_path") or ""
        is_ambiguous = resolution_path.endswith("_ambiguous")
        is_not_found = not result.get("success") and result.get("entity_id") is None and not result.get("error")
        return bool(result.get("voice_followup")) or (
            is_not_found and (is_ambiguous or (result.get("speech") or "").rstrip().endswith("?"))
        )

    async def _handle_multi_action(
        self,
        actions: list[dict],
        task: DispatchTask,
        agent_id: str,
        span_collector,
        timing_marks: tuple[float, float, float, float],
        *,
        dropped_actions: int = 0,
    ) -> TaskResult:
        """Execute several parsed action blocks sequentially and merge the results.

        ``dropped_actions`` counts action blocks beyond the per-turn cap
        (``_MAX_ACTIONS_PER_TURN``) that were not executed: the speech says
        so and ``metadata["actions_dropped"]`` records the count.

        Multi-action turns (the LLM emitted one fenced JSON block per
        requested action) run in utterance order -- never parallelized --
        so per-action ``ha_action`` spans stay ordered. A raising action
        degrades to a per-action error result and the loop continues with
        the next action. ``timing_marks`` carries the ``_handle_task_inner``
        marks ``(t0, t1, t2, t3)`` for the dispatch-timing log line.
        """
        _t0, _t1, _t2, _t3 = timing_marks
        logger.info("multi_action agent=%s actions=%d", agent_id, len(actions))
        results: list[dict] = []
        for action in actions:
            try:
                results.append(await self._execute_parsed_action(action, task, agent_id, span_collector))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Action execution failed for %s action=%s", agent_id, redact_sensitive_values(action))
                entity = action.get("entity", "the device")
                results.append(
                    {
                        "success": False,
                        "entity_id": None,
                        "new_state": None,
                        "speech": f"Sorry, I could not execute the action on {entity}.",
                        # Carries an error so a turn where EVERY action
                        # raised still surfaces ACTION_FAILED like the
                        # single-action path does.
                        "error": {
                            "code": AgentErrorCode.ACTION_FAILED,
                            "message": f"Could not execute the action on {entity}.",
                            "recoverable": True,
                        },
                    }
                )
        _t4 = time.perf_counter()

        # Rare edge: a directive result (e.g. a timer-native delegation)
        # cannot be merged into a combined action result -- surface it alone.
        for result in results:
            if result.get("directive"):
                logger.warning("multi_action: directive result in multi-action turn for %s", agent_id)
                return TaskResult(
                    speech=result.get("speech", ""),
                    directive=result.get("directive"),
                    reason=result.get("reason"),
                    metadata={
                        **self._executor_metadata(result),
                        "speech_source": result.get("speech_source", SPEECH_SOURCE_TEMPLATE),
                    },
                    voice_followup=bool(result.get("voice_followup")),
                )

        # Turn-level error only when EVERY action failed with an executor
        # error that validates as AgentError. Partial failures are not
        # turn errors (same philosophy as multi-agent dispatch).
        executor_errors: list[AgentError] = []
        for result in results:
            raw_error = result.get("error")
            if raw_error is None:
                continue
            try:
                executor_errors.append(
                    raw_error if isinstance(raw_error, AgentError) else AgentError.model_validate(raw_error)
                )
            except ValidationError:
                logger.debug("multi_action: result error failed AgentError validation", exc_info=True)
        turn_error = executor_errors[0] if len(executor_errors) == len(results) else None

        # Anaphora/cache surface: the ids every action resolved to
        # (successful results only, deduped in execution order).
        entity_ids = list(
            dict.fromkeys(
                str(result["entity_id"]) for result in results if result.get("success") and result.get("entity_id")
            )
        )

        metadata = self._executor_metadata(results[0])
        # One unconfirmed action hedges the whole merged speech: the
        # orchestrator must not personality-mediate it into a success claim.
        if any((result.get("metadata") or {}).get("verify_outcome") == VERIFY_UNVERIFIED for result in results):
            metadata["verify_outcome"] = VERIFY_UNVERIFIED
        speech = " ".join(s for result in results if (s := (result.get("speech") or "").strip()))
        speech_sources = [
            result.get("speech_source", SPEECH_SOURCE_TEMPLATE)
            for result in results
            if (result.get("speech") or "").strip()
        ]
        if dropped_actions:
            metadata["actions_dropped"] = dropped_actions
            not_done = (
                f"I only carried out the first {len(actions)} actions; "
                f"{dropped_actions} more {'was' if dropped_actions == 1 else 'were'} not executed."
            )
            speech = f"{speech} {not_done}" if speech else not_done
            speech_sources.append(SPEECH_SOURCE_TEMPLATE)
        metadata["speech_source"] = _merge_speech_sources(speech_sources)
        _t5 = time.perf_counter()
        logger.info(
            "dispatch_timing agent=%s pre_entities=%.1fms entities=%.1fms llm_parse=%.1fms ha_action=%.1fms post_action=%.1fms total=%.1fms",
            agent_id,
            (_t1 - _t0) * 1000,
            (_t2 - _t1) * 1000,
            (_t3 - _t2) * 1000,
            (_t4 - _t3) * 1000,
            (_t5 - _t4) * 1000,
            (_t5 - _t0) * 1000,
        )
        return TaskResult(
            # Per-action confirmations merged into one utterance.
            speech=speech,
            metadata=metadata,
            voice_followup=any(self._result_requests_voice_followup(result) for result in results),
            error=turn_error,
            # Headline action result mirrors the single-action path: the
            # FIRST result's fields, plus the full acted-on id list. The
            # explicit ``multi_action`` flag keeps the turn out of the
            # action cache even when every block hit the same entity or
            # only one block succeeded (``entity_ids`` would hold one id).
            action_executed=self._action_executed_from_result(
                actions[0], results[0], entity_ids=entity_ids, multi_action=len(actions) > 1
            ),
            actions_executed=[self._action_executed_from_result(a, r) for a, r in zip(actions, results, strict=True)],
        )

    def _handle_parse_miss(self, task: DispatchTask, response: str) -> TaskResult:
        """Return the fallback result when the LLM response has no valid action.

        FOLLOW_UP_QUESTION: when the stripped fallback speech is a
        clarifying question (see ``_is_clarifying_question``), request a
        voice follow-up so the user's answer is re-dispatched. Normal prose
        answers keep ``voice_followup=False``.
        """
        clarification = self._parse_miss_clarification(task, response)
        if clarification is not None:
            return clarification
        return TaskResult(
            speech=strip_json_blocks(response),
            voice_followup=False,
            metadata={"speech_source": SPEECH_SOURCE_LLM},
        )

    def _parse_miss_clarification(self, task: DispatchTask, response: str) -> TaskResult | None:
        """Clarifying answer for a parse miss, or ``None`` when there is none.

        Two cases ask the user instead of failing: an action object that
        failed validation (nothing executed, so the surrounding prose -- which
        may claim success -- is replaced by a localized clarification), and a
        natural-language clarifying question from the LLM (the text
        is a leading question, see ``_is_clarifying_question``), passed through with ``voice_followup``. Agents that
        otherwise answer a parse miss with ``PARSE_ERROR`` call this first so
        a question such as "for how long?" still reaches the user.
        """
        rejected = find_rejected_action_objects(response)
        if rejected:
            # The LLM tried to act but its action object failed validation
            # (e.g. ``"entity": null``). Nothing executed, so the prose around
            # it -- which may claim success -- must not be spoken.
            logger.warning(
                "Rejected %d invalid action object(s) for %s: %s",
                len(rejected),
                self.agent_card.agent_id,
                redact_sensitive_values(rejected),
            )
            language = task.context.language if task.context else None
            return TaskResult(
                speech=_invalid_action_speech(rejected, language, self._entity_actions),
                voice_followup=True,
                metadata={"parse_miss": "invalid_action", "speech_source": SPEECH_SOURCE_TEMPLATE},
            )
        speech = strip_json_blocks(response)
        if _is_clarifying_question(speech):
            return TaskResult(speech=speech, voice_followup=True, metadata={"speech_source": SPEECH_SOURCE_LLM})
        return None

    async def handle_task(self, task: DispatchTask) -> TaskResult:
        # FLOW-CTX-1 (0.18.6): expose the incoming TaskContext so
        # domain-specific ``_do_execute`` implementations can pick up
        # satellite area, device_id and request source without
        # plumbing an extra kwarg through every executor signature.
        # Stored in ContextVars (reset in ``finally``) so concurrent
        # requests on the same singleton agent instance stay isolated.
        context_token = _current_task_context_var.set(task.context)
        task_token = _current_task_var.set(task)
        playback_token = request_playback.set(None)
        # P2 resolver efficiency: clear any inherited visible-entries
        # snapshot; the pre-LLM keyword recall publishes a fresh one
        # for the post-LLM ``resolve_and_validate_entity`` pass-through.
        visible_entries_token = set_request_visible_entries(None, None, None)
        # ENTITY_RESOLUTION_REWORK: clear any inherited candidate-id gate;
        # the pre-LLM keyword recall publishes fresh values for the
        # executor's closed-contract validation.
        candidate_ids_token = set_request_candidate_ids(None)
        # Approval gate: sensitive calls (unlock, arm/disarm, opening a
        # garage door/gate/door) are held in this collector on interactive
        # turns and turned into one approval question below; on other turns
        # the gate refuses them (see app.agents.approval_gate).
        approval_token, approval_collector = open_approval_collector(
            approval_is_interactive(task.context, task.conversation_id)
        )
        try:
            try:
                result = await self._handle_task_inner(task)
                if approval_collector.held:
                    result = await build_approval_result(
                        task,
                        result,
                        approval_collector.held,
                        agent_id=self.agent_card.agent_id,
                        entity_index=self._entity_index,
                    )
                return result
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled failure in %s", self.agent_card.agent_id)
                return _with_speech_source(
                    self._error_result(
                        AgentErrorCode.INTERNAL,
                        "Sorry, something went wrong while handling that request.",
                    ),
                    SPEECH_SOURCE_TEMPLATE,
                )
        finally:
            close_approval_collector(approval_token)
            reset_request_candidate_ids(candidate_ids_token)
            reset_request_visible_entries(visible_entries_token)
            request_playback.reset(playback_token)
            _current_task_var.reset(task_token)
            _current_task_context_var.reset(context_token)

    async def _llm_call_deadline(self, task_started: float) -> float | None:
        """Absolute ``time.monotonic()`` deadline for the domain LLM call, or None.

        Derived from the agent's dispatch budget minus the time this task has
        already spent (``task_started`` is a ``time.perf_counter()`` mark).
        None when no budget is resolvable; the LLM call then runs unbounded.
        """
        try:
            budget = await self._resolve_dispatch_budget_sec()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Dispatch budget unavailable for %s", self.agent_card.agent_id, exc_info=True)
            return None
        if not isinstance(budget, int | float) or isinstance(budget, bool) or budget <= 0:
            return None
        elapsed = max(0.0, time.perf_counter() - task_started)
        return time.monotonic() + float(budget) - elapsed

    async def _handle_task_inner(self, task: DispatchTask) -> TaskResult:
        _t0 = time.perf_counter()
        # Pre-initialize the dispatch-timing marks: a failing candidate
        # recall degrades fail-soft and must not break the timing log.
        _t1 = _t2 = _t0
        agent_id = self.agent_card.agent_id
        span_collector = task.span_collector
        system_prompt = await self._load_prompt_async(self._prompt_name)

        # Inject language directive for non-English users AFTER the static
        # prompt body (P3 prompt-prefix hygiene; previously PREPENDED). The
        # static head -- including the English-only few-shot examples
        # (Directive 13) -- stays byte-stable across languages so provider
        # prompt-prefix caching can hit it. Placing the directive
        # immediately after the examples also keeps it closer to the
        # generation point (recency), which counters example language
        # bleed; the directive text itself is unchanged.
        language = None
        if task.context:
            language = task.context.language
        if language and language.lower() not in ("en", "english", ""):
            lang_directive = (
                f"CRITICAL LANGUAGE INSTRUCTION: The user's language is {language}.\n"
                f"Respond in {language}.\n"
                f"Copy entity, device, room, and scene names verbatim from the user's message.\n"
                f"NEVER translate entity names to English, regardless of what language the few-shot examples use.\n"
                f"If a few-shot example uses a different language than the user, copy the example's STRUCTURE but keep the USER's original entity names unchanged.\n"
                f'Write the "confirmation" field of every JSON action block in {language_code_to_name(language)}.'
            )
            system_prompt = f"{system_prompt}\n\n{lang_directive}"

        # Inject time/location context (append: data, not constraint rule)
        time_location = self._build_time_location_context(task.context, include_speaker=self._receives_speaker_context)
        if time_location:
            system_prompt += f"\n\n{time_location}"

        # Generic state-aware output rules (Phase 3). The conditional block is
        # appended only for agents whose executor evaluates the condition field.
        system_prompt += (
            "\n\nOutput rules:\n"
            "- ALWAYS output a JSON action block when an action is determinable; otherwise respond with natural text only.\n"
            "- Execute the action the user explicitly requested, using only the actions documented in your prompt above.\n"
            "- The injected entity states above are for context only. Do NOT describe them in your response.\n"
            '- Only use toggle when the user explicitly says "toggle".'
        )
        if self._supports_conditions:
            system_prompt += (
                "\n\nConditional actions:\n"
                '- When the user says "if X, then Y", use the optional "condition" field.\n'
                "- The condition references another entity by name and an expected state.\n"
                '- Example JSON: {"action": "turn_on", "entity": "Keller", "condition": {"entity": "outdoor brightness", "state": "dark"}}'
            )

        # Inject the keyword-recall candidate block (closed contract). The
        # candidate block already carries entity states -- no separate
        # resolve/state-context pass runs before the LLM. The recall runs
        # in the parent context so the visible-entries snapshot ContextVar
        # it publishes propagates to the post-LLM executor validation.
        candidate_context: str | None = None
        recalled: list[tuple[Any, RecallScore]] | None = None
        try:
            async with _optional_span(span_collector, "entity_resolution", agent_id=agent_id) as er_span:
                _t1 = time.perf_counter()
                candidate_context, recalled = await self._candidate_context_or_none(task)
                _t2 = time.perf_counter()
                er_span["metadata"]["recall_ms"] = round((_t2 - _t1) * 1000, 1)
                # Keyword recall (closed contract): surface the candidate
                # pool in the trace so recall gaps are debuggable.
                scored_recall = recalled or []
                er_span["metadata"]["recall_count"] = len(scored_recall)
                er_span["metadata"]["recall_candidates"] = [
                    {
                        "entity_id": getattr(entry, "entity_id", "") or "",
                        "hits": {
                            "name": hits[0],
                            "fuzzy_name": hits[1],
                            "identity": hits[2],
                            "area": hits[3],
                        },
                    }
                    for entry, hits in scored_recall
                ]
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Candidate recall failed for %s", agent_id, exc_info=True)
            candidate_context = None
            recalled = None

        if recalled is not None:
            # Publish the closed-contract gate for the post-LLM executor
            # validation: recalled candidate ids plus the last_entities ids
            # (anaphora hints stay validatable). Published here in the
            # parent context because a ContextVar set inside a gather child
            # would not propagate back.
            candidate_ids = {getattr(entry, "entity_id", "") or "" for entry, _hits in recalled}
            candidate_ids.discard("")
            if task.context:
                candidate_ids.update(le.entity_id for le in task.context.last_entities if le.entity_id)
            set_request_candidate_ids(candidate_ids)

        if candidate_context:
            system_prompt += f"\n\n{candidate_context}"

        # ENTITY_RES_REDESIGN Phase 6: anaphora recency hints render next to
        # the candidate block.
        last_entities_context = self._build_last_entities_context(task)
        if last_entities_context:
            system_prompt += f"\n\n{last_entities_context}"

        messages = [{"role": "system", "content": system_prompt}]

        if task.context and task.context.conversation_turns:
            self._append_conversation_turn_messages(messages, task.context.conversation_turns)

        # The orchestrator condenses the user's request into a task written in
        # the user's own language. Agents receive only the distilled description,
        # not the raw user_text.
        user_content = self._wrap_user_input(task.description)

        messages.append({"role": "user", "content": user_content})

        # No LLM timeout retry for domain agents: a retried call (timeout +
        # backoff + full second attempt) plus the HA action can outlive the
        # A2A dispatch timeout, so the orchestrator would fall back after
        # the action already ran. Transient provider errors (rate limit,
        # overload, 5xx) are still retried once inside the LLM client -- they
        # fail before any action is parsed or executed -- but only while the
        # dispatch-budget deadline leaves room for another attempt (without a
        # known budget: only after a fast failure).
        llm_kwargs: dict[str, Any] = {"retry_on_timeout": False}
        llm_deadline = await self._llm_call_deadline(_t0)
        if llm_deadline is not None:
            llm_kwargs["deadline"] = llm_deadline
        try:
            if span_collector:
                async with span_collector.start_span("llm_call", agent_id=agent_id) as span:
                    response = await self._call_llm(messages, span_collector=span_collector, **llm_kwargs)
                    span["metadata"]["model"] = agent_id
                    span["metadata"]["llm_response"] = redact_sensitive_text(response[:500] if response else "")
            else:
                response = await self._call_llm(messages, **llm_kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("LLM call failed for %s: %s", agent_id, str(e)[:200])
            return _with_speech_source(
                self._error_result(
                    AgentErrorCode.LLM_ERROR,
                    "The language model could not complete this request. Please try again.",
                ),
                SPEECH_SOURCE_TEMPLATE,
            )

        _t3 = time.perf_counter()

        if not response:
            logger.warning("LLM returned empty response for %s task: %s", agent_id, task.description[:100])
            return _with_speech_source(
                self._error_result(
                    AgentErrorCode.LLM_EMPTY_RESPONSE,
                    "The language model did not return a response. Please try again.",
                ),
                SPEECH_SOURCE_TEMPLATE,
            )

        actions = parse_actions(response)
        dropped_actions = 0
        if len(actions) >= _MAX_ACTIONS_PER_TURN:
            # Only a capped turn can have dropped blocks; re-parse to count them.
            _, dropped_actions = parse_actions_capped(response)

        # Path A: Action(s) + HA client -> execute
        if actions and self._ha_client:
            # Multi-action turn: the LLM emitted several fenced action
            # blocks. They run sequentially in utterance order, each with
            # its own ha_action span, and their results are merged.
            if len(actions) > 1:
                return await self._handle_multi_action(
                    actions,
                    task,
                    agent_id,
                    span_collector,
                    (_t0, _t1, _t2, _t3),
                    dropped_actions=dropped_actions,
                )
            action = actions[0]
            try:
                result = await self._execute_parsed_action(action, task, agent_id, span_collector)

                _t4 = time.perf_counter()

                # FOLLOW_UP_QUESTION: every clarifying question produced on a
                # not-found result -- the LLM/deterministic localized
                # clarification (speech ends with "?") or the targeted
                # deterministic disambiguation ("_ambiguous", no "?") --
                # requests a voice follow-up. When _clarify_on_not_found is
                # False the plain English statement has no trailing "?" and
                # is_ambiguous is False, so the flag stays False.
                resolution_path = (result.get("metadata") or {}).get("resolution_path") or ""
                is_ambiguous = resolution_path.endswith("_ambiguous")
                final_speech = result.get("speech") or ""
                is_not_found = not result.get("success") and result.get("entity_id") is None and not result.get("error")
                followup_question = is_not_found and (is_ambiguous or final_speech.rstrip().endswith("?"))

                # speech_source contract: the orchestrator reads
                # metadata["speech_source"] ("confirmation" / "template" / "llm").
                # An empty speech falls back to ``_default_result_speech`` (template).
                speech_source = (
                    result.get("speech_source", SPEECH_SOURCE_TEMPLATE) if final_speech else SPEECH_SOURCE_TEMPLATE
                )
                metadata = self._executor_metadata(result, agent_id=agent_id, action=action.get("action"))
                metadata["speech_source"] = speech_source
                if followup_question and recalled:
                    _record_spoken_choices(metadata, final_speech, recalled)
                _t5 = time.perf_counter()
                logger.info(
                    "dispatch_timing agent=%s pre_entities=%.1fms entities=%.1fms llm_parse=%.1fms ha_action=%.1fms post_action=%.1fms total=%.1fms",
                    agent_id,
                    (_t1 - _t0) * 1000,
                    (_t2 - _t1) * 1000,
                    (_t3 - _t2) * 1000,
                    (_t4 - _t3) * 1000,
                    (_t5 - _t4) * 1000,
                    (_t5 - _t0) * 1000,
                )
                if result.get("directive"):
                    return TaskResult(
                        speech=result.get("speech", ""),
                        directive=result.get("directive"),
                        reason=result.get("reason"),
                        metadata=metadata,
                        voice_followup=bool(result.get("voice_followup")) or followup_question,
                    )
                explicit_error = result.get("error")
                if explicit_error:
                    error = explicit_error
                    if not isinstance(error, AgentError):
                        error = AgentError.model_validate(explicit_error)
                    return TaskResult(
                        speech=result.get("speech", ""),
                        error=error,
                        metadata=metadata,
                        voice_followup=bool(result.get("voice_followup")) or followup_question,
                    )
                return TaskResult(
                    speech=final_speech or _default_result_speech(result),
                    metadata=metadata,
                    voice_followup=bool(result.get("voice_followup")) or followup_question,
                    action_executed=self._action_executed_from_result(action, result),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Action execution failed for %s action=%s", agent_id, redact_sensitive_values(action))
                entity = action.get("entity", "the device")
                return _with_speech_source(
                    self._error_result(
                        AgentErrorCode.ACTION_FAILED,
                        f"Sorry, I could not execute the action on {entity}.",
                    ),
                    SPEECH_SOURCE_TEMPLATE,
                )

        # Path B: Action but no HA client
        if actions and not self._ha_client:
            first_action = actions[0]
            logger.warning(
                "Action parsed but ha_client is None for %s: %s", agent_id, redact_sensitive_values(first_action)
            )
            entity = first_action.get("entity", "the device")
            return _with_speech_source(
                self._error_result(
                    AgentErrorCode.HA_UNAVAILABLE,
                    f"I understood the request for {entity}, but the smart home connection is currently unavailable.",
                    recoverable=False,
                ),
                SPEECH_SOURCE_TEMPLATE,
            )

        # Path C: No action (informational)
        clarification = self._handle_parse_miss(task, response)
        if clarification.voice_followup and recalled:
            _record_spoken_choices(clarification.metadata, clarification.speech, recalled)
        return clarification


# ---------------------------------------------------------------------------
# Config-driven domain agent infrastructure (Part 2B)
# ---------------------------------------------------------------------------


class _ConfigurableDomainAgent(ActionableAgent):
    """Domain agent whose behaviour is driven by the @agent decorator metadata.

    Standard agents (light, climate, cover, vacuum, scene, security,
    presence, media, music, automation) are instantiated through this class.  Agents that
    need unique logic (TimerAgent, ListsAgent, CalendarAgent) continue to
    use their own subclasses.
    """

    def __init__(self, ha_client=None, entity_index=None, entity_matcher=None) -> None:
        meta = getattr(self.__class__, "_agent_meta", {})
        self._prompt_name = meta.get("prompt_name", "")
        self._allowed_domains = meta.get("allowed_domains")
        super().__init__(ha_client=ha_client, entity_index=entity_index, entity_matcher=entity_matcher)

    async def _do_execute(self, action, ha_client, entity_index, entity_matcher, *, agent_id, span_collector=None):
        ctx = self._get_current_task_context()
        area_id = ctx.area_id if ctx else None
        playback = request_playback.get()
        if agent_id in {"media-agent", "music-agent"} and (action.get("entity_id") or "").startswith("number."):
            from app.agents.assistant_volume import execute_assistant_volume

            control = playback.assistant_control if playback else None
            if not control or action["entity_id"] != control.entity_id:
                return {"success": False, "entity_id": None, "cacheable": False}
            return await execute_assistant_volume(action, control.entity_id, ha_client, entity_index, agent_id)

        kwargs: dict[str, Any] = {
            "preferred_area_id": area_id,
            "task_context": ctx,
        }

        meta = getattr(self.__class__, "_agent_meta", {})
        executor_module = meta.get("executor_module", "")
        executor_name = meta.get("executor_name", "")

        import importlib as _importlib

        t0 = time.perf_counter()
        executor_fn = getattr(_importlib.import_module(executor_module), executor_name)
        t1 = time.perf_counter()
        sig = _inspect.signature(executor_fn)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        t2 = time.perf_counter()
        result = await executor_fn(
            action,
            ha_client,
            entity_index,
            entity_matcher,
            agent_id=agent_id,
            span_collector=span_collector,
            **filtered,
        )
        if playback:
            # Even an unscoped player choice can depend on the originating device.
            result["cacheable"] = False
        t3 = time.perf_counter()
        logger.debug(
            "_do_execute %s: import=%.1fms prep=%.1fms exec=%.1fms total=%.1fms",
            agent_id,
            (t1 - t0) * 1000,
            (t2 - t1) * 1000,
            (t3 - t2) * 1000,
            (t3 - t0) * 1000,
        )
        return result

    @property
    def agent_card(self) -> AgentCard:
        meta = getattr(self.__class__, "_agent_meta", {})
        card_kwargs: dict[str, Any] = {
            "agent_id": meta.get("agent_id", ""),
            "name": meta.get("name", ""),
            "description": meta.get("description", ""),
            "skills": meta.get("skills", []),
            "endpoint": meta.get("endpoint", ""),
        }
        expected_latency = meta.get("expected_latency")
        if expected_latency:
            card_kwargs["expected_latency"] = expected_latency
        timeout_sec = meta.get("timeout_sec")
        if timeout_sec is not None:
            card_kwargs["timeout_sec"] = timeout_sec
        return AgentCard(**card_kwargs)


# -- Domain agent classes (decorated, registered via @agent) ------------------


@agent(
    agent_id="light-agent",
    name="Light Agent",
    description=(
        "Controls and queries lights, switches, and illuminance sensors: on/off, toggle, "
        "brightness, color, color temperature. Reports light/switch status and light-level "
        "readings. Lists all lights and switches. Reads Home Assistant Recorder history for "
        "lights, switches, and illuminance sensors (e.g. how long a light was on yesterday)."
    ),
    skills=[
        "light_control",
        "switch_control",
        "brightness",
        "color",
        "toggle",
        "illuminance_sensor",
        "light_status",
        "light_query",
        "switch_status",
        "switch_query",
        "entity_history",
        "recorder_history",
    ],
    prompt_name="light",
    allowed_domains=frozenset({"light", "switch", "sensor"}),
    executor_module="app.agents.light_executor",
    executor_name="execute_light_action",
    entity_actions=light_executor.ENTITY_ACTIONS,
    entity_free_actions=light_executor.ENTITY_FREE_ACTIONS,
)
class LightAgent(_ConfigurableDomainAgent):
    _supports_conditions = True


@agent(
    agent_id="climate-agent",
    name="Climate Agent",
    description=(
        "Controls and queries climate/HVAC devices, fans, humidifiers, environmental sensors, "
        "and local weather conditions/forecasts. Set temperature, HVAC mode, fan speed, "
        "humidity, turn on/off. Control fans: speed, preset mode, oscillation, direction. "
        "Control humidifiers: target humidity, mode. Reads sensors: temperature, humidity, "
        "pressure, dew point, wind, precipitation. Queries weather entities for current "
        "conditions and forecasts."
    ),
    skills=[
        "temperature",
        "hvac_mode",
        "fan_speed",
        "humidity",
        "climate_on_off",
        "sensor_reading",
        "climate_status",
        "sensor_query",
        "weather_sensor",
        "current_weather",
        "weather_forecast",
        "entity_history",
        "recorder_history",
        "fan_control",
        "fan_speed",
        "fan_preset",
        "fan_oscillate",
        "fan_direction",
        "humidifier_control",
        "humidifier_humidity",
        "humidifier_mode",
    ],
    prompt_name="climate",
    allowed_domains=frozenset({"climate", "sensor", "weather", "fan", "humidifier"}),
    executor_module="app.agents.climate_executor",
    executor_name="execute_climate_action",
    entity_actions=climate_executor.ENTITY_ACTIONS,
    entity_free_actions=climate_executor.ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class ClimateAgent(_ConfigurableDomainAgent):
    @staticmethod
    def _build_time_location_context(context: TaskContext | None, *, include_speaker: bool = False) -> str:
        block = BaseAgent._build_time_location_context(context, include_speaker=include_speaker)
        if not context or not context.local_time:
            return block
        try:
            today = date.fromisoformat(context.local_time[:10])
        except ValueError:
            return block
        dates = ((today + timedelta(days=offset)).isoformat() for offset in range(8))
        calendar = ", ".join(day + _weekday_suffix(day) for day in dates)
        return f"{block}\nLocal calendar from today: {calendar}"


@agent(
    agent_id="cover-agent",
    name="Cover Agent",
    description=(
        "Controls and queries covers, blinds, curtains, shutters, garage doors, gates, "
        "awnings, and windows: open, close, stop, set position, and tilt control. "
        "Reports cover status including current position and tilt position. "
        "Lists all cover entities."
    ),
    skills=[
        "cover_control",
        "open",
        "close",
        "stop",
        "set_position",
        "tilt_control",
        "query_cover_state",
        "list_covers",
        "entity_history",
        "recorder_history",
    ],
    prompt_name="cover",
    allowed_domains=frozenset({"cover"}),
    executor_module="app.agents.cover_executor",
    executor_name="execute_cover_action",
    entity_actions=cover_executor.ENTITY_ACTIONS,
    entity_free_actions=cover_executor.ENTITY_FREE_ACTIONS,
)
class CoverAgent(_ConfigurableDomainAgent):
    pass


@agent(
    agent_id="vacuum-agent",
    name="Vacuum Agent",
    description=(
        "Controls and queries robot vacuum cleaners: start cleaning, pause, stop, "
        "return to base, clean spot, locate, and set fan speed. Reports vacuum state "
        "including battery level, fan speed, and status. Lists all vacuum entities."
    ),
    skills=[
        "vacuum_control",
        "start",
        "pause",
        "stop",
        "return_to_base",
        "clean_spot",
        "set_fan_speed",
        "locate",
        "query_vacuum_state",
        "list_vacuums",
    ],
    prompt_name="vacuum",
    allowed_domains=frozenset({"vacuum"}),
    executor_module="app.agents.vacuum_executor",
    executor_name="execute_vacuum_action",
    entity_actions=vacuum_executor.ENTITY_ACTIONS,
    entity_free_actions=vacuum_executor.ENTITY_FREE_ACTIONS,
)
class VacuumAgent(_ConfigurableDomainAgent):
    pass


@agent(
    agent_id="scene-agent",
    name="Scene Agent",
    description=(
        "Activates Home Assistant scenes with optional transition timing. "
        "Lists available scenes and checks if a scene exists."
    ),
    skills=["scene_activate", "scene_list", "scene_query"],
    prompt_name="scene",
    allowed_domains=frozenset({"scene"}),
    executor_module="app.agents.scene_executor",
    executor_name="execute_scene_action",
    entity_actions=scene_executor.ENTITY_ACTIONS,
    entity_free_actions=scene_executor.ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class SceneAgent(_ConfigurableDomainAgent):
    pass


@agent(
    agent_id="security-agent",
    name="Security Agent",
    description=(
        "Controls and queries locks, alarm panels, cameras, and security sensors "
        "(motion, door, window, doorbell, smoke, gas). Lock/unlock, arm/disarm, "
        "camera on/off. Reports status and lists all security devices. Reads Home "
        "Assistant Recorder history for those entities (e.g. door open events yesterday). "
        "Showing a camera picture on a TV or screen is media-agent."
    ),
    skills=[
        "lock_control",
        "alarm_control",
        "camera_control",
        "door_sensor",
        "window_sensor",
        "motion_sensor",
        "doorbell",
        "smoke_sensor",
        "security_status",
        "security_query",
        "entity_history",
        "recorder_history",
    ],
    prompt_name="security",
    allowed_domains=frozenset({"alarm_control_panel", "lock", "camera", "binary_sensor", "sensor"}),
    executor_module="app.agents.security_executor",
    executor_name="execute_security_action",
    entity_actions=security_executor.ENTITY_ACTIONS,
    entity_free_actions=security_executor.ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class SecurityAgent(_ConfigurableDomainAgent):
    pass


@agent(
    agent_id="presence-agent",
    name="Presence Agent",
    description=(
        "Answers read-only questions about where the people of the household are, from Home "
        "Assistant person entities and device trackers: who is at home or away, how many people "
        "are at home, whether a named person is at home, and which zone a person is in (home, "
        "away, or a named zone such as work). Never changes anything. Not for room occupancy or "
        "motion sensors (security-agent) or for who the speaking user is (general-agent)."
    ),
    skills=["presence_query", "who_is_home", "people_count", "person_location"],
    prompt_name="presence",
    allowed_domains=frozenset({"person", "device_tracker"}),
    executor_module="app.agents.presence_executor",
    executor_name="execute_presence_action",
    entity_actions=presence_executor.ENTITY_ACTIONS,
    entity_free_actions=presence_executor.ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class PresenceAgent(_ConfigurableDomainAgent):
    """Read-only presence answers; an unknown or hidden person gets one plain statement, no device question."""

    _clarify_on_not_found = False


@agent(
    agent_id="media-agent",
    name="Media Agent",
    description=(
        "Controls generic media players (TV, Chromecast, streaming devices): "
        "on/off, play/pause/stop, volume, mute, input/source selection. "
        "Shows a camera's live picture on a TV or screen and plays a media URL or media item "
        "on a compatible player. "
        "Reports TV and video playback status. Use music-agent for current songs, artists and Music Assistant."
    ),
    skills=[
        "tv_control",
        "speaker_control",
        "casting",
        "playback",
        "volume_control",
        "mute",
        "source_selection",
        "camera_stream_to_screen",
        "play_media_url",
        "media_status",
        "playback_query",
    ],
    prompt_name="media",
    allowed_domains=frozenset({"media_player"}),
    executor_module="app.agents.media_executor",
    executor_name="execute_media_action",
    entity_actions=media_executor.ENTITY_ACTIONS,
    entity_free_actions=media_executor.ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class MediaAgent(_ConfigurableDomainAgent):
    pass


@agent(
    agent_id="music-agent",
    name="Music Agent",
    description=(
        "Controls music playback via Music Assistant: play, pause, skip, volume, "
        "shuffle, repeat, library search, queue management, playlist/artist/album "
        "selection, moving current music playback to another room or speaker, "
        "sharing playback across rooms, grouping and ungrouping speakers. "
        "Identifies the currently playing track, title and artist on speakers and lists music players."
    ),
    skills=[
        "music_playback",
        "volume_control",
        "playlist_selection",
        "library_search",
        "queue_management",
        "shuffle",
        "repeat",
        "music_status",
        "current_track_and_artist",
        "playback_query",
    ],
    prompt_name="music",
    allowed_domains=frozenset({"media_player"}),
    executor_module="app.agents.music_executor",
    executor_name="execute_music_action",
    entity_actions=music_executor.ENTITY_ACTIONS,
    entity_free_actions=music_executor.ENTITY_FREE_ACTIONS,
    expected_latency="high",
)
class MusicAgent(_ConfigurableDomainAgent):
    pass


@agent(
    agent_id="automation-agent",
    name="Automation Agent",
    description=(
        "Enables, disables, triggers, creates, updates, deletes, and queries "
        "Home Assistant automations. Reports status (enabled/disabled, last triggered time). "
        "Lists all automations."
    ),
    skills=[
        "automation_enable",
        "automation_disable",
        "automation_trigger",
        "automation_status",
        "automation_query",
        "automation_create",
        "automation_update",
        "automation_delete",
        "automation_config",
    ],
    prompt_name="automation",
    allowed_domains=frozenset({"automation", "script"}),
    executor_module="app.agents.automation_executor",
    executor_name="execute_automation_action",
    entity_actions=automation_executor.ENTITY_ACTIONS,
    entity_free_actions=automation_executor.ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class AutomationAgent(_ConfigurableDomainAgent):
    """Automation agent: create/update/delete are proposed first and written only after confirmation."""

    async def _handle_task_inner(self, task: DispatchTask) -> TaskResult:
        # A pending automation proposal for this conversation turns the turn
        # into a confirmation answer (LLM-classified, see automation_confirmation).
        from app.agents.automation_confirmation import handle_pending_automation_answer

        answered = await handle_pending_automation_answer(self, task)
        if answered is not None:
            return answered
        return await super()._handle_task_inner(task)

    async def _do_execute(self, action, ha_client, entity_index, entity_matcher, *, agent_id, span_collector=None):
        # Resolved at call time so tests can patch the executor module.
        from app.agents import automation_executor

        task = self._get_current_task()
        return await automation_executor.execute_automation_action(
            action,
            ha_client,
            entity_index,
            entity_matcher,
            agent_id=agent_id,
            span_collector=span_collector,
            conversation_id=task.conversation_id if task else None,
        )


DomainAgent = _ConfigurableDomainAgent
