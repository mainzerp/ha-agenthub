"""Orchestrator agent for intent classification and task dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
import uuid
import weakref
from collections.abc import AsyncGenerator
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from app.a2a._request import build_send_request, build_stream_request
from app.a2a.protocol import JsonRpcRequest
from app.agents.agent_registry import CachedAgentRegistry
from app.agents.approval import handle_pending_approval
from app.agents.base import BaseAgent
from app.agents.cache_orchestrator import CacheOrchestrator
from app.agents.cancel_speech import generate_cancel_speech
from app.agents.classification_engine import ClassificationEngine, _RecoverableClassificationError
from app.agents.conversation_manager import ConversationManager, extract_resolved_entities
from app.agents.conversation_scope import (
    ConversationIdentity,
    conversation_device,
    conversation_identity,
    current_identity,
)
from app.agents.decorator import agent
from app.agents.dispatch_manager import (
    _CANNED_ACTION_UNCONFIRMED_SPEECH,
    _CANNED_GENERAL_ERROR_SPEECH,
    _CANNED_TIMEOUT_SPEECH,
    CANNED_CODE_ACTION_UNCONFIRMED,
    CANNED_CODE_AGENT_ERROR,
    CANNED_CODE_TIMEOUT,
    RETRYABLE_CANNED_CODES,
    DispatchManager,
)
from app.agents.enrollment_turn import handle_enrollment_turn
from app.agents.filler_coordinator import FillerCoordinator, FillerGeneration
from app.agents.followup import choices_from_metadata, organic_followup_allowed, resolve_voice_followup, spoken_choices
from app.agents.language_detect import detect_user_language, warm_up_language_detector
from app.agents.mediation import (
    TEMPLATE_SPEECH_SOURCES,
    MediationService,
    MediationStreamError,
    StreamedSpeechFilter,
    _strip_followup_tag,
    is_english_language,
    needs_template_localization,
    normalize_reasoning_effort,
    speech_source_of,
    verify_unconfirmed_of,
)
from app.agents.personalization import (
    mediation_speaker_kwargs,
    personalization_user_id,
    requester_identity,
    speaker_profile_id,
)
from app.agents.preferences import bind_preferences, current_preferences, prepare_preferences
from app.agents.prompt_builder import contains_no_content_sentinel
from app.agents.sanitize import strip_markdown, strip_markdown_markers, strip_parenthetical_asides
from app.agents.speaker_topics import SpeakerTopics, classification_topic
from app.agents.task_pipeline import PipelineDirector
from app.agents.turn_scope import SPEAKER_SCOPE_WAIT_S, scope_turns_to_speaker
from app.agents.visual_delivery import DisplayAdapter, DisplayDelivery, visual_from_result
from app.analytics.collector import track_request, track_request_background
from app.analytics.tracer import _optional_span, record_request_attribute, sanitize_trace_value
from app.cache.cache_manager import ActionReplayOutcome, RoutingSkipOutcome
from app.db.repository import SettingsRepository
from app.defaults import MEDIATION_MERGE_REASONING_EFFORT_KEY, MEDIATION_REASONING_EFFORT_KEY
from app.ha_client.action_marker import HaActionMarker, track_ha_actions
from app.ha_client.devices import apply_device_origin
from app.ha_client.home_context import populate_task_context_home_context
from app.ha_client.persons import PersonMatch, get_person_directory
from app.memory import get_memory_service
from app.models.agent import (
    CANCEL_INTERACTION_AGENT,
    FALLBACK_AGENT,
    NOISE_AGENT,
    AgentCard,
    BackgroundTask,
    DispatchTask,
    IngressTask,
    LastEntity,
    TaskContext,
    source_allows_filler,
    source_is_stateless_task,
)
from app.models.visual import WeatherForecast
from app.voice import PendingSpeakerLookup, discard_pending_speaker, start_speaker_lookup

logger = logging.getLogger(__name__)

_PERSONALITY_CACHE_TTL_SEC: float = 300.0
# Settings read once by ``_load_mediation_config`` and refreshed on write
# (the stream timeouts are read per call and need no reload).
_MEDIATION_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "mediation.model",
        "mediation.temperature",
        "mediation.max_tokens",
        MEDIATION_REASONING_EFFORT_KEY,
        MEDIATION_MERGE_REASONING_EFFORT_KEY,
    }
)


class _StreamDispatchTimeoutError(Exception):
    """The streaming agent dispatch exceeded its per-agent time budget."""


async def _positive_float_setting(key: str, default: float) -> float:
    """Read a float setting; fall back to ``default`` when missing, invalid or <= 0."""
    try:
        value = float(await SettingsRepository.get_value(key, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _stringify_error(err: Any) -> str | None:
    """Normalize a chunk ``error`` value to ``str | None`` (Phase-1 contract).

    ``StreamToken.error`` is ``str | None``; early-exit and background paths
    historically attached ``{"code", "message", "recoverable"}`` dicts,
    which crashed pydantic validation inside every streaming generator.
    Dict payloads are logged at debug in full and reduced to their
    ``message`` (fallback ``code``); the structured early-exit dict stays
    available in ``prelude.early_exit`` for logs/traces.
    """
    if err is None:
        return None
    if isinstance(err, str):
        return err
    if isinstance(err, dict):
        logger.debug("Stringifying dict-shaped chunk error: %s", err)
        message = err.get("message") or err.get("code")
        return str(message) if message else "unknown error"
    return str(err)


async def _cancel_filler_future(filler_future: asyncio.Task | None) -> None:
    """Cancel a filler task that is no longer needed and retrieve its outcome.

    Filler generation starts speculatively before classification (or at
    dispatch time with ``filler.speculative_start`` off); when the agent
    answers before the threshold, the target is not filler-eligible, or the
    turn exits early, the filler task is cancelled here. A cancellation
    already in progress is drained without interrupting cleanup again.
    Suppress the filler's own cancellation while awaiting cleanup. Retrieve
    an already-finished task's exception so it never logs
    "exception was never retrieved". A cancellation of the *calling* task
    that lands during that await is not swallowed: it is re-raised once the
    filler has unwound.
    """
    if filler_future is None:
        return
    if not filler_future.done():
        current = asyncio.current_task()
        cancelling_before = current.cancelling() if current is not None else 0
        if not filler_future.cancelling():
            filler_future.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await filler_future
        if current is not None and current.cancelling() > cancelling_before:
            raise asyncio.CancelledError
    elif not filler_future.cancelled():
        filler_future.exception()


async def _cancel_speaker_lookup(speaker_lookup: PendingSpeakerLookup | None) -> None:
    """Cancel an unfinished speaker lookup when the prelude exits early."""
    if speaker_lookup is not None:
        await speaker_lookup.cancel()


# Upper bound for the requesting-person lookup (HA user -> person.*). It runs
# concurrently with memory search and classification, so the join before
# dispatch normally costs nothing; a slow HA fetch keeps filling the cache
# in the background while this turn goes on without a name.
_REQUESTER_LOOKUP_TIMEOUT_SEC = 1.5


def _start_requester_lookup(task: Any, ha_client: Any) -> asyncio.Task[PersonMatch | None] | None:
    """Start the person lookup for the request's HA user (None without user or HA client)."""
    context = getattr(task, "context", None)
    user_id = getattr(context, "user_id", None) if context is not None else None
    if not user_id or ha_client is None:
        return None
    return asyncio.create_task(
        get_person_directory().lookup(ha_client, user_id, timeout=_REQUESTER_LOOKUP_TIMEOUT_SEC),
        name="requester-person-lookup",
    )


async def _cancel_requester_lookup(lookup: asyncio.Task[PersonMatch | None] | None) -> None:
    """Cancel an unfinished requester lookup when the prelude exits early."""
    if lookup is not None and not lookup.done():
        lookup.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await lookup


async def _attach_requester_person(
    task: Any, lookup: asyncio.Task[PersonMatch | None] | None, span_collector: Any
) -> None:
    """Join the requester lookup and attach the person to ``task.context`` and the root span.

    Personalization wording only: ``task.context.user_id`` is never changed.
    """
    if lookup is None:
        return
    try:
        person = await lookup
    except Exception:
        logger.debug("Requester person lookup failed", exc_info=True)
        return
    _apply_requester_person(task, person, span_collector)


def _apply_requester_person(task: Any, person: PersonMatch | None, span_collector: Any) -> None:
    context = getattr(task, "context", None)
    if person is None or context is None:
        return
    context.requester_person = person.entity_id
    context.requester_name = person.name
    record_request_attribute(span_collector, "requester_person", person.entity_id)
    if person.name:
        record_request_attribute(span_collector, "requester_name", person.name)


def _attach_cached_requester_person(task: Any, ha_client: Any, span_collector: Any) -> None:
    """Action-cache replay: attach the requester person from the warm person map only.

    Never waits (a cold map yields no name and starts a background refresh),
    so the cache-hit path keeps its latency. The name feeds the trace row
    only: replayed speech is never personalized. ``user_id`` is unchanged.
    """
    context = getattr(task, "context", None)
    user_id = getattr(context, "user_id", None) if context is not None else None
    if not user_id or ha_client is None:
        return
    try:
        person = get_person_directory().lookup_cached(ha_client, user_id)
    except Exception:
        logger.debug("Cached requester person lookup failed", exc_info=True)
        return
    _apply_requester_person(task, person, span_collector)


def _consume_memory_task_result(memory_task: asyncio.Task, state: dict[str, Any] | None = None) -> None:
    """Done-callback for abandoned memory searches: consume/log the outcome.

    When a trace span state is attached, mark the span as abandoned and
    resolve it so the ``memory_retrieval`` span closes as soon as the late
    search finishes.
    """
    if state is not None:
        state["metadata"].update({"matches_attached": False, "abandoned": True})
        state["resolved"].set()
    if memory_task.cancelled():
        return
    exc = memory_task.exception()
    if exc is not None:
        logger.debug("Session-memory search failed", exc_info=exc)


# Bounds for the per-match ``memories`` list on the memory_retrieval span.
# Snippets are redacted on the FULL text before truncation (a cut token
# could otherwise fall under the long-token threshold), then truncated.
_MEMORY_TRACE_MAX_ENTRIES = 10
_MEMORY_TRACE_SNIPPET_CHARS = 150


def _memory_match_field(match: Any, name: str) -> Any:
    return match.get(name) if isinstance(match, dict) else getattr(match, name, None)


def _memory_trace_entries(matches: Any, attached: bool) -> list[dict[str, Any]]:
    """Bounded, single-line trace view of the memory matches (one entry per match)."""
    entries: list[dict[str, Any]] = []
    for match in list(matches or [])[:_MEMORY_TRACE_MAX_ENTRIES]:
        redacted = sanitize_trace_value(str(_memory_match_field(match, "matched_text") or ""), key="snippet")
        snippet = " ".join(str(redacted).split())
        if len(snippet) > _MEMORY_TRACE_SNIPPET_CHARS:
            snippet = snippet[: _MEMORY_TRACE_SNIPPET_CHARS - 3].rstrip() + "..."
        similarity = _memory_match_field(match, "similarity")
        conversation_id = _memory_match_field(match, "conversation_id")
        entries.append(
            {
                "conversation_id": str(conversation_id) if conversation_id else None,
                "session_id": _memory_match_field(match, "session_id"),
                "turn_id": _memory_match_field(match, "turn_id"),
                "similarity": round(float(similarity), 4) if similarity is not None else None,
                "last_turn_at": _memory_match_field(match, "last_turn_at"),
                "snippet": snippet,
                "continuation_count": len(_memory_match_field(match, "continuation_turns") or []),
                "attached": attached,
            }
        )
    return entries


async def _trace_memory_retrieval(
    search_task: asyncio.Task,
    span_collector: Any,
    state: dict[str, Any],
) -> None:
    """Record the ``memory_retrieval`` span for a concurrent memory search.

    Opens when the search task starts (concurrent with ``classify``) and
    closes when ``_resolve_memory_context`` (or the abandon callback) sets
    ``state["resolved"]``. Only suffix-safe / innocuous metadata keys, plus
    the bounded ``memories`` list (one entry per match, ``attached`` set
    when the matches reached the task context) and the effective search
    ``scope`` reported through ``state["search_info"]``.
    """
    async with _optional_span(span_collector, "memory_retrieval", agent_id="orchestrator") as span:
        try:
            matches = await asyncio.shield(search_task)
        except asyncio.CancelledError:
            span["metadata"]["cancelled"] = True
            raise
        # search exceptions propagate -> start_span records status="error"
        top = matches[0] if matches else None
        span["metadata"]["match_count"] = len(matches) if matches else 0
        if top is not None:
            similarity = getattr(top, "similarity", None) if not isinstance(top, dict) else top.get("similarity")
            if similarity is not None:
                span["metadata"]["top_similarity"] = round(float(similarity), 4)
            conversation_id = (
                getattr(top, "conversation_id", None) if not isinstance(top, dict) else top.get("conversation_id")
            )
            if conversation_id:
                span["metadata"]["matched_conversation_id"] = str(conversation_id)
        await state["resolved"].wait()
        span["metadata"].update(state["metadata"])
        scope = (state.get("search_info") or {}).get("scope")
        if scope:
            span["metadata"]["scope"] = scope
        if matches:
            span["metadata"]["memories"] = _memory_trace_entries(
                matches, bool(state["metadata"].get("matches_attached"))
            )


# ``memory_retrieval`` span ``skip_reason`` for a turn that never searched memory.
MEMORY_SKIP_STATELESS_TASK = "stateless_task"

# Root-span ``noise_reason`` for a turn finalized as noise without classification.
NOISE_REASON_WAKE_WORD_ONLY = "wake_word_only"


async def _record_memory_retrieval_skipped(span_collector: Any, reason: str) -> None:
    """Record a ``memory_retrieval`` span for a turn that skipped the memory search.

    Keeps the trace explicit (``skipped`` plus ``skip_reason``) instead of
    leaving the span out. Trace only.
    """
    async with _optional_span(span_collector, "memory_retrieval", agent_id="orchestrator") as span:
        span["metadata"]["skipped"] = True
        span["metadata"]["skip_reason"] = reason
        span["metadata"]["match_count"] = 0


async def _search_memory_after_speaker(
    memory_service: Any,
    user_text: str,
    conversation_id: str | None,
    speaker_lookup: PendingSpeakerLookup,
    span_state: dict[str, Any] | None = None,
) -> Any:
    """Session-memory search for an anonymous request with a pending speaker lookup.

    Waits for the speaker result (bounded by the lookup's own ``wait_ms``
    budget, which dispatch waits for anyway) so a voice-identified speaker
    linked to a Home Assistant user searches their own memory bucket; else
    the anonymous bucket. Personalization only: ``task.context.user_id`` is
    never changed.
    """
    voice_user_id = await speaker_lookup.wait_ha_user_id()
    if span_state is not None:
        span_state["metadata"]["search_user_id"] = voice_user_id
        if voice_user_id:
            span_state["metadata"]["identity_source"] = "voice"
    return await memory_service.search(
        user_text,
        voice_user_id,
        current_conversation_id=conversation_id,
        search_info=span_state.get("search_info") if span_state is not None else None,
    )


async def _resolve_memory_context(
    task: IngressTask,
    memory_task: asyncio.Task | None,
    memory_service: Any,
    span_state: dict[str, Any] | None = None,
) -> None:
    """Resolve the session-memory prelude task into ``task.context.memory_context``.

    Wait behavior follows the ``memory.wait_mode`` setting:
    ``best_effort`` takes the result only when the search already
    finished during classification -- zero added latency; a still-pending
    task keeps running with a done-callback that consumes its outcome.
    ``blocking`` (default) waits up to ``memory.wait_timeout_ms`` and
    proceeds with ``memory_context=None`` on timeout. Failures never
    block dispatch.

    ``span_state`` (when given) feeds the ``memory_retrieval`` trace span:
    each outcome records its wait metadata and signals ``resolved``; for
    abandoned (still-pending) searches the signal is deferred to the
    done-callback so the span closes when the late search finishes.
    """
    if memory_task is None or memory_service is None:
        return
    try:
        wait_mode, wait_timeout_ms = await memory_service.wait_config()
        matches: Any = None
        if wait_mode == "blocking":
            try:
                matches = await asyncio.wait_for(asyncio.shield(memory_task), timeout=wait_timeout_ms / 1000)
            except TimeoutError:
                if not memory_task.done():
                    # Abandoned: the done-callback resolves the span state
                    # when the late search finishes.
                    memory_task.add_done_callback(lambda t: _consume_memory_task_result(t, span_state))
                    if span_state is not None:
                        span_state["metadata"].update(
                            {"wait_mode": wait_mode, "timed_out": True, "matches_attached": False}
                        )
                elif span_state is not None:
                    span_state["metadata"].update(
                        {"wait_mode": wait_mode, "timed_out": True, "matches_attached": False}
                    )
                    span_state["resolved"].set()
        elif memory_task.done():
            matches = memory_task.result()
        else:
            # Abandoned best-effort search: the done-callback resolves the
            # span state when the late search finishes.
            memory_task.add_done_callback(lambda t: _consume_memory_task_result(t, span_state))
        attached = False
        try:
            if matches and task.context is not None:
                task.context.memory_context = [asdict(m) if is_dataclass(m) else dict(m) for m in matches]
                attached = True
                top = task.context.memory_context[0]
                logger.info(
                    "Session memory: %d match(es) attached (top session=%s sim=%.3f)",
                    len(matches),
                    top.get("conversation_id", "?"),
                    float(top.get("similarity") or 0.0),
                )
        finally:
            # ``matches_attached`` reflects what actually reached the task
            # context; the span state is resolved even if attaching failed.
            if span_state is not None and not span_state["resolved"].is_set() and memory_task.done():
                span_state["metadata"].update(
                    {"wait_mode": wait_mode, "timed_out": False, "matches_attached": attached}
                )
                span_state["resolved"].set()
    except Exception:
        logger.debug("Session-memory resolution failed", exc_info=True)


@dataclass
class PipelinePreludeResult:
    """Shared prelude result for streaming and non-streaming pipelines.

    Fields are computed once and consumed by both :meth:`_handle_task_impl`
    and :meth:`_handle_task_stream_impl`. ``early_exit`` signals that the
    caller should short-circuit; its dict carries the logic result so each
    caller formats it for its own output channel.
    """

    conversation_id: str
    detected_language: str
    lang_turns: list
    span_collector: Any
    classifications: list[tuple[str, str, float | None]]
    routing_cached: bool
    target_agent: str
    condensed_task: str
    confidence: float | None
    used_origin_context: bool
    early_exit: dict[str, Any] | None = None
    # ENTITY_RESOLUTION_REWORK (R-B): entry id of the served routing-cache
    # hit, so a failed cached-agent turn can invalidate the entry at
    # finalization time. None when the turn was not routing-cached.
    routing_entry_id: str | None = None


@dataclass
class StreamingContext:
    """Encapsulates streaming-specific state for a single request.

    Fields correspond to the local variables in ``_handle_task_stream_impl``
    that track filler state, collected speech, stream errors, and progress.
    """

    filler_sent: bool = False
    filler_text_sent: str = ""
    filler_generated: bool = False
    # Why a generated filler was not sent (e.g. "agent_first"); None if sent.
    filler_skip_reason: str | None = None
    filler_send_ms: float = 0.0
    collected_speech: list[str] = field(default_factory=list)
    stream_directive: str | None = None
    stream_reason: str | None = None
    action_executed: Any = None
    stream_error: str | None = None
    stream_voice_followup: bool = False
    followup_choices: tuple[str, ...] = ()
    # P0 first-frame latency: True once at least one agent token was relayed
    # downstream as a non-terminal chunk (mediation inactive for the turn).
    relayed_tokens: bool = False
    # ``metadata["speech_source"]`` from the agent's terminal chunk.
    speech_source: str | None = None
    # The terminal chunk reports an action whose new state was not confirmed
    # (``verify_unconfirmed_of``): personality mediation is skipped.
    verify_unconfirmed: bool = False
    # True when the terminal chunk's English template speech was held back
    # from the token relay so finalization can localize it first.
    speech_held_for_localization: bool = False
    visual_response: WeatherForecast | None = None

    def __post_init__(self) -> None:
        pass

    def reset_buffer(self) -> None:
        self.collected_speech.clear()

    def append_speech(self, token: str) -> None:
        if token:
            self.collected_speech.append(token)


@dataclass
class _FillerSlot:
    """Per-turn owner of the streaming filler-generation task.

    The prelude fills it speculatively (before classification) when
    ``filler.speculative_start`` is on; the dispatch paths reuse that task or
    start one at dispatch time. :meth:`OrchestratorAgent._handle_task_stream_impl`
    cancels whatever is left in its ``finally``, so no exit path leaves a
    filler LLM call running.
    """

    # ``time.perf_counter()`` at request start (the turn's ``t0_request``).
    t0: float
    generation: FillerGeneration | None = None

    @property
    def task(self) -> asyncio.Task | None:
        return self.generation.task if self.generation is not None else None


def _apply_filler_rejection(span: dict[str, Any], generation: FillerGeneration | None) -> None:
    """Record why validation dropped the generated filler (no-op when it was not rejected)."""
    reason = getattr(generation, "rejected_reason", None)
    if not reason:
        return
    span["metadata"]["rejected_reason"] = reason
    span["metadata"]["rejected_text"] = generation.outcome.get("rejected_text", "")  # type: ignore[union-attr]
    span["metadata"]["was_sent"] = False
    span["metadata"]["cancelled"] = False
    span["metadata"]["cancel_reason"] = "rejected"


def _apply_filler_generate_timing(span: dict[str, Any], generation: FillerGeneration, t0_request_utc: datetime) -> None:
    """Pin a ``filler_generate`` span to the real generation window."""
    span["metadata"]["speculative"] = generation.speculative
    span["start_time"] = (t0_request_utc + timedelta(milliseconds=generation.start_ms)).isoformat()
    span["_override_duration_ms"] = round(generation.duration_ms(), 2)


@agent(
    agent_id="orchestrator",
    name="Orchestrator",
    description="Routes user requests to the appropriate specialized agent.",
    skills=["intent_classification", "task_routing"],
    needs_entity_matcher=False,
    factory=lambda app, filler: OrchestratorAgent(
        dispatcher=app.state.dispatcher,
        registry=app.state.registry,
        cache_manager=getattr(app.state, "cache_manager", None),
        ha_client=getattr(app.state, "ha_client", None),
        entity_index=getattr(app.state, "entity_index", None),
        filler_agent=filler,
        display_adapter=getattr(app.state, "display_adapter", None),
    ),
)
class OrchestratorAgent(BaseAgent):
    """Classifies user intent and dispatches to specialized agents via A2A."""

    def __init__(
        self,
        dispatcher,
        registry=None,
        cache_manager=None,
        ha_client=None,
        entity_index=None,
        filler_agent=None,
        agent_registry: CachedAgentRegistry | None = None,
        event_bus=None,
        display_adapter: DisplayAdapter | None = None,
    ) -> None:
        super().__init__(ha_client=ha_client, entity_index=entity_index)
        self._dispatcher = dispatcher
        self._cache_manager = cache_manager
        self._filler_agent = filler_agent
        self._event_bus = event_bus
        self._display_adapter = display_adapter
        self._display_delivery = DisplayDelivery()
        self._default_timeout: int = 5
        self._mediation_model: str | None = None
        self._mediation_temperature: float = 0.3
        self._mediation_max_tokens: int = 2048
        # "" = inherit the orchestrator agent config's reasoning effort.
        self._mediation_reasoning_effort: str = ""
        self._mediation_merge_reasoning_effort: str = ""
        self._max_dispatch_timeout: float = 60.0
        self._calendar_injector = None
        if ha_client is not None and entity_index is not None:
            from app.agents.calendar_injector import CalendarReminderInjector

            self._calendar_injector = CalendarReminderInjector(ha_client, entity_index, llm_call=self._call_llm)

        self._registry_value = registry
        self._agent_registry = agent_registry or CachedAgentRegistry(
            registry=registry,
            default_timeout=self._default_timeout,
            max_dispatch_timeout=self._max_dispatch_timeout,
        )

        # Decomposed module instances
        self._conversation_manager = ConversationManager()
        self._speaker_topics = SpeakerTopics()
        self._dispatch_manager = DispatchManager(
            dispatcher=dispatcher,
            agent_registry=self._agent_registry,
            ha_client=ha_client,
            resolve_dispatch_timeout=self._resolve_dispatch_timeout,
            settings_repo=SettingsRepository,
        )
        self._classification_engine = ClassificationEngine(
            agent_registry=self._agent_registry,
            cache_manager=cache_manager,
            call_llm=self._call_llm,
            load_prompt_async=self._load_prompt_async,
            get_turns=self._conversation_manager.get_turns,
            wrap_user_input=self._wrap_user_input,
            append_conversation_turn_messages=self._append_conversation_turn_messages,
            entity_index=entity_index,
            get_pending_agent=lambda cid: self._conversation_manager.popped_pending_agent(cid),
            get_pending_choices=lambda cid, question: self._conversation_manager.popped_pending_choices(cid, question),
        )
        self._cache_orchestrator = CacheOrchestrator(
            cache_manager=cache_manager,
            entity_index=entity_index,
            ha_client=ha_client,
            agent_registry=self._agent_registry,
            calendar_injector=self._calendar_injector,
            get_turns=self._conversation_manager.get_turns,
            store_turn=self._conversation_manager.store_turn,
            create_trace=self._create_trace,
        )
        self._pipeline_director = PipelineDirector(
            cache_manager=cache_manager,
            calendar_injector=self._calendar_injector,
            cache_orchestrator=self._cache_orchestrator,
            classification_engine=self._classification_engine,
            dispatch_manager=self._dispatch_manager,
            conversation_manager=self._conversation_manager,
            call_llm=self._call_llm,
            load_prompt_async=self._load_prompt_async,
            get_turns=self._get_turns,
            pipeline_record_classify_span=self._pipeline_record_classify_span,
            handle_sequential_send=self._handle_sequential_send,
            merge_responses=self._merge_responses,
            create_trace=self._create_trace,
            finalize_single_agent_response=self._finalize_single_agent_response,
            # Resolved at call time so instance-level patches take effect.
            roll_organic_followup=lambda task, has_error: self._roll_organic_followup(task, has_error=has_error),
        )

    @property
    def _mediation(self) -> MediationService:
        """Lazily-created MediationService.

        Laziness (rather than eager construction in ``__init__``) preserves the
        ``OrchestratorAgent.__new__(...)`` construction pattern used by some unit
        tests: those build a bare instance and set only the ``_mediation_*``
        attributes, then call ``_mediate_response``. An eager ``__init__``
        assignment would be absent in that case and raise ``AttributeError``.
        The service holds no own state, so creating it on first access is free.
        """
        cached = self.__dict__.get("_mediation_service")
        if cached is None:
            cached = MediationService(self)
            self.__dict__["_mediation_service"] = cached
        return cached

    @property
    def _filler_coord(self) -> FillerCoordinator:
        """Lazily-created FillerCoordinator (see :attr:`_mediation`)."""
        cached = self.__dict__.get("_filler_coord_service")
        if cached is None:
            cached = FillerCoordinator(
                settings_repo=SettingsRepository,
                agent_registry=self._agent_registry,
                dispatcher=self._dispatcher,
                dispatch_manager=self._dispatch_manager,
            )
            self.__dict__["_filler_coord_service"] = cached
        return cached

    def apply_pipeline_strategies(self, strategies: dict[str, Any]) -> None:
        """Apply strategy overrides from PluginContext to PipelineDirector.

        ``strategies`` is a dict keyed by phase name
        (``"cache_replay"``, ``"classification"``, ``"dispatch"``,
        ``"finalization"``). Values are strategy instances conforming to
        the corresponding ABC in :mod:`pipeline_strategies`.
        """
        _setters: dict[str, Any] = {
            "cache_replay": self._pipeline_director.set_cache_replay_strategy,
            "classification": self._pipeline_director.set_classification_strategy,
            "dispatch": self._pipeline_director.set_dispatch_strategy,
            "finalization": self._pipeline_director.set_finalization_strategy,
        }
        for phase, strategy in strategies.items():
            setter = _setters.get(phase)
            if setter is not None:
                setter(strategy)
            else:
                logger.warning("Unknown pipeline strategy phase: %s", phase)

    @property
    def _registry(self):
        return self._registry_value

    @_registry.setter
    def _registry(self, value):
        self._registry_value = value
        if hasattr(self, "_agent_registry") and self._agent_registry is not None:
            self._agent_registry._registry = value

    async def initialize(self) -> None:
        """Load reliability config from DB and warm langdetect. Call during startup."""
        await self._load_reliability_config()
        await self._load_mediation_config()
        self._register_mediation_reload_listener()
        try:
            # Directive 9: langdetect loads its profiles synchronously on the
            # first call; pay that once at startup, off the event loop.
            await asyncio.to_thread(warm_up_language_detector)
        except Exception:
            logger.debug("Language detector warm-up failed", exc_info=True)

    async def _load_reliability_config(self) -> None:
        """Read the dispatch timeouts from settings."""
        try:
            val = await SettingsRepository.get_value("a2a.default_timeout", "5")
            self._default_timeout = int(val) if val is not None else 5
        except (ValueError, TypeError):
            logger.debug("Invalid a2a.default_timeout value, using default", exc_info=True)
        try:
            val = await SettingsRepository.get_value("a2a.max_dispatch_timeout", "60")
            self._max_dispatch_timeout = float(val) if val is not None else 60.0
        except (ValueError, TypeError):
            logger.debug("Invalid a2a.max_dispatch_timeout value, using default", exc_info=True)
        # P2-2: invalidate per-agent cache so changes to settings or
        # AgentCard.timeout_sec are picked up on the next dispatch.
        self._agent_registry.set_default_timeout(self._default_timeout)
        self._agent_registry.set_max_dispatch_timeout(self._max_dispatch_timeout)
        self._agent_registry.invalidate_caches()
        logger.info(
            "Orchestrator reliability config: timeout=%ds max_dispatch_timeout=%.1fs",
            self._default_timeout,
            self._max_dispatch_timeout,
        )

    async def _resolve_dispatch_timeout(self, agent_id: str) -> float:
        """Return the dispatch timeout (seconds) for ``agent_id``.

        P2-2 (FLOW-TIMEOUT-1): delegates to :class:`CachedAgentRegistry`.
        """
        return await self._agent_registry.resolve_dispatch_timeout(
            agent_id,
            default_timeout=self._default_timeout,
            settings_repo=SettingsRepository,
        )

    async def _load_mediation_config(self) -> None:
        """Read mediation/merge override params from settings."""
        try:
            val = await SettingsRepository.get_value("mediation.model", "")
            self._mediation_model = val if val else None
        except (ValueError, TypeError):
            self._mediation_model = None
        try:
            val = await SettingsRepository.get_value("mediation.temperature", "0.3")
            self._mediation_temperature = float(val) if val is not None else 0.3
        except (ValueError, TypeError):
            self._mediation_temperature = 0.3
        try:
            val = await SettingsRepository.get_value("mediation.max_tokens", "2048")
            self._mediation_max_tokens = int(val) if val is not None else 2048
        except (ValueError, TypeError):
            self._mediation_max_tokens = 2048
        try:
            val = await SettingsRepository.get_value(MEDIATION_REASONING_EFFORT_KEY, "")
            self._mediation_reasoning_effort = normalize_reasoning_effort(val, MEDIATION_REASONING_EFFORT_KEY)
        except (ValueError, TypeError):
            self._mediation_reasoning_effort = ""
        try:
            val = await SettingsRepository.get_value(MEDIATION_MERGE_REASONING_EFFORT_KEY, "")
            self._mediation_merge_reasoning_effort = normalize_reasoning_effort(
                val, MEDIATION_MERGE_REASONING_EFFORT_KEY
            )
        except (ValueError, TypeError):
            self._mediation_merge_reasoning_effort = ""
        logger.info(
            "Mediation config: model=%s temperature=%.1f max_tokens=%d reasoning_effort=%s merge_reasoning_effort=%s",
            self._mediation_model or "(orchestrator default)",
            self._mediation_temperature,
            self._mediation_max_tokens,
            self._mediation_reasoning_effort or "(inherit)",
            self._mediation_merge_reasoning_effort or "(inherit)",
        )

    def _register_mediation_reload_listener(self) -> None:
        """Re-read the mediation config whenever one of its settings is written.

        Applies model/temperature/max_tokens/reasoning-effort changes to the
        next LLM call without a restart. The service reads the in-memory
        values, so the hot path stays free of DB access. Registered once per
        instance; the listener holds only a weak reference.
        """
        if self.__dict__.get("_mediation_reload_registered"):
            return
        self.__dict__["_mediation_reload_registered"] = True
        ref = weakref.ref(self)

        async def _on_settings_write(key: str) -> None:
            orch = ref()
            if orch is not None and key in _MEDIATION_CONFIG_KEYS:
                await orch._load_mediation_config()

        SettingsRepository.register_write_listener(_on_settings_write)

    async def _get_personality_cached(self) -> str:
        """Return cached personality prompt with 300-second TTL."""
        now_ = time.monotonic()
        cache_ts = getattr(self, "_personality_cache_ts", None)
        if cache_ts is not None and now_ - cache_ts < _PERSONALITY_CACHE_TTL_SEC:
            return getattr(self, "_personality_cache_value", "")
        try:
            personality = await SettingsRepository.get_value("personality.prompt", "")
        except asyncio.CancelledError:
            raise
        except Exception:
            personality = ""
        self._personality_cache_ts = now_
        self._personality_cache_value = personality
        return personality

    async def _get_known_agents(self) -> set[str]:
        return await self._classification_engine._get_known_agents()

    async def _resolve_language(
        self, user_text: str, context_language: str | None = None, turns: list[dict[str, Any]] | None = None
    ) -> str:
        """Resolve effective language: DB setting > auto-detect > turns-detect > fallback."""
        setting = await SettingsRepository.get_value("language", "auto")
        if setting and setting != "auto":
            return setting  # Manual override from settings
        # Auto-detect from user text. langdetect is synchronous and
        # CPU-bound: run it in a worker thread (Directive 9).
        detected = await asyncio.to_thread(detect_user_language, user_text, "")
        if detected:
            return detected
        # Low confidence on short text - try with recent conversation context
        if turns:
            user_turns = [t.get("content", "") for t in turns if t.get("role") == "user"]
            if user_turns:
                combined = " ".join(user_turns[-3:]) + " " + user_text
                detected = await asyncio.to_thread(detect_user_language, combined, "")
                if detected:
                    return detected
        return context_language or "en"

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            agent_id="orchestrator",
            name="Orchestrator",
            description="Routes user requests to the appropriate specialized agent.",
            skills=["intent_classification", "task_routing"],
            endpoint="local://orchestrator",
        )

    async def _dispatch_fallback(
        self,
        request: JsonRpcRequest,
        target_agent: str,
        span_collector,
        reason: str,
    ) -> tuple[str, Any] | None:
        return await self._dispatch_manager.dispatch_fallback(request, target_agent, span_collector, reason)

    async def _dispatch_single(
        self,
        target_agent: str,
        condensed_task: str,
        user_text: str,
        conversation_id: str | None,
        turns: list[dict[str, Any]],
        span_collector,
        incoming_context: TaskContext | None = None,
        skip_dispatch_span: bool = False,
        *,
        resolved_language: str | None = None,
    ) -> tuple[str, str, dict[str, Any] | None]:
        return await self._dispatch_manager.dispatch_single(
            target_agent,
            condensed_task,
            user_text,
            conversation_id,
            turns,
            span_collector,
            incoming_context=incoming_context,
            skip_dispatch_span=skip_dispatch_span,
            resolved_language=resolved_language,
        )

    async def _handle_sequential_send(
        self,
        classifications: list[tuple[str, str, float | None]],
        user_text: str,
        conversation_id: str,
        turns: list[dict[str, Any]],
        span_collector,
        incoming_context,
        *,
        resolved_language: str | None = None,
    ) -> tuple[str, str, dict[str, Any] | None]:
        """Handle sequential dispatch: content agent(s) -> send agent.

        Every content leg runs (concurrently); their texts are joined in
        classification order into the delivered content. When any leg fails
        nothing is sent and the user hears "content unavailable" -- a partial
        delivery would silently drop a requested part.

        Returns (routed_to, speech, result_dict) like _dispatch_single.
        """
        content_agents = [(a, t, c) for a, t, c in classifications if a != "send-agent"]
        send_classification = next(((a, t, c) for a, t, c in classifications if a == "send-agent"), None)

        if not send_classification:
            logger.warning("_handle_sequential_send called without send-agent classification")
            return await self._dispatch_single(
                classifications[0][0],
                classifications[0][1],
                user_text,
                conversation_id,
                turns,
                span_collector,
                incoming_context=incoming_context,
                resolved_language=resolved_language,
            )

        _send_agent_id, send_task_text, _send_confidence = send_classification

        from app.agents.send import _CONTENT_SEPARATOR, localized_send_speech

        content_language = resolved_language or (incoming_context.language if incoming_context else None) or "en"
        content_results: list[dict[str, Any] | None] = []
        content_dispatched = False
        if content_agents:
            content_dispatched = True
            content_context = TaskContext(
                conversation_turns=turns,
                device_id=incoming_context.device_id if incoming_context else None,
                area_id=incoming_context.area_id if incoming_context else None,
                device_name=incoming_context.device_name if incoming_context else None,
                area_name=incoming_context.area_name if incoming_context else None,
                user_id=incoming_context.user_id if incoming_context else None,
                source=incoming_context.source if incoming_context else "api",
                language=content_language,
                sequential_send=True,
                injection_detected=incoming_context.injection_detected if incoming_context else False,
                # Session memory: matches resolved by the prelude overlap task.
                memory_context=incoming_context.memory_context if incoming_context else None,
                # Follow-up signal: pending-question state attached by the prelude.
                pending_question=incoming_context.pending_question if incoming_context else None,
                is_followup=incoming_context.is_followup if incoming_context else False,
                # Speaker identification: prompt context only, never auth.
                speaker=incoming_context.speaker if incoming_context else None,
                # Requesting person (HA user -> person.*): wording only.
                requester_person=incoming_context.requester_person if incoming_context else None,
                requester_name=incoming_context.requester_name if incoming_context else None,
                # Phase 6: anaphora recency hints ride the content leg like
                # the rest of the conversation context.
                last_entities=list(incoming_context.last_entities) if incoming_context else [],
                # AI task: vision pre-step image description (untrusted context).
                attachment_description=incoming_context.attachment_description if incoming_context else None,
            )

            if self._ha_client:
                await populate_task_context_home_context(content_context, self._ha_client)

            async def _content_leg(content_aid: str, content_task: str) -> tuple[str, str, dict[str, Any] | None]:
                async with _optional_span(span_collector, "dispatch_content", agent_id=content_aid) as span:
                    leg = await self._dispatch_single(
                        content_aid,
                        content_task,
                        user_text,
                        conversation_id,
                        turns,
                        span_collector,
                        incoming_context=content_context,
                        skip_dispatch_span=True,
                        resolved_language=resolved_language,
                    )
                    span["metadata"]["content_agent"] = leg[0]
                    span["metadata"]["content_length"] = len(leg[1] or "")
                    span["metadata"]["agent_response"] = leg[1] or ""
                    span["metadata"]["condensed_task"] = content_task
                return leg

            legs = await asyncio.gather(*(_content_leg(a, t) for a, t, _ in content_agents))
            content_agent_id = ", ".join(leg[0] for leg in legs)
            content_results = [leg[2] for leg in legs]
            leg_speeches = [leg[1] or "" for leg in legs]
            # An empty leg fails the whole delivery below (a sentinel in any
            # leg survives the join and fails it too).
            content_speech = "" if any(not sp.strip() for sp in leg_speeches) else "\n\n".join(leg_speeches)
        else:
            content_speech = turns[-1].get("content", "") if turns else ""
            content_agent_id = "conversation-history"

        if not content_speech:
            no_content_speech = localized_send_speech("no_content_available", content_language)
            return (
                "send-agent",
                no_content_speech,
                {
                    "speech": no_content_speech,
                    "error": {
                        "code": "parse_error",
                        "recoverable": True,
                    },
                },
            )

        # The content leg signals "cannot produce content" with the sentinel
        # from the sequential-send prompt addendum; never deliver it.
        content_failed = contains_no_content_sentinel(content_speech)
        if content_dispatched:
            content_failed = content_failed or any(
                res is None or bool(res.get("error")) or bool(res.get("partial_failure")) for res in content_results
            )
        if content_failed:
            fallback_speech = localized_send_speech("content_unavailable", content_language)
            return (
                "send-agent",
                fallback_speech,
                {
                    "speech": fallback_speech,
                    "error": {
                        "code": "content_unavailable",
                        "recoverable": True,
                    },
                },
            )

        augmented_task = f"{send_task_text}{_CONTENT_SEPARATOR}{content_speech}"

        async with _optional_span(span_collector, "dispatch_send", agent_id="send-agent") as span:
            _send_aid, send_speech, send_result = await self._dispatch_single(
                "send-agent",
                augmented_task,
                user_text,
                conversation_id,
                turns,
                span_collector,
                incoming_context=incoming_context,
                skip_dispatch_span=True,
                resolved_language=resolved_language,
            )
            span["metadata"]["send_target"] = send_task_text
            span["metadata"]["content_from"] = content_agent_id
            span["metadata"]["agent_response"] = send_speech or ""
            span["metadata"]["condensed_task"] = augmented_task

        routed_to = f"{content_agent_id}, send-agent"

        merged_result = dict(send_result) if send_result else {}
        if any(res and res.get("voice_followup") for res in content_results):
            merged_result["voice_followup"] = True

        return routed_to, send_speech, merged_result

    # ------------------------------------------------------------------
    # Shared helpers to reduce duplication between handle_task / handle_task_stream
    # ------------------------------------------------------------------

    async def _try_cache_replay(
        self,
        *,
        task: IngressTask | None = None,
        user_text: str,
        language: str = "en",
        requesting_agent_id: str = "orchestrator",
        span_collector=None,
    ) -> tuple[ActionReplayOutcome | None, RoutingSkipOutcome | None]:
        return await self._cache_orchestrator.try_cache_replay(
            task=task,
            user_text=user_text,
            language=language,
            requesting_agent_id=requesting_agent_id,
            span_collector=span_collector,
            check_visibility=self._cached_action_is_still_visible,
            exec_cached_action=self._execute_cached_action,
        )

    async def _cached_action_is_still_visible(self, agent_id: str, entity_id: str) -> bool:
        return await self._cache_orchestrator.cached_action_is_still_visible(agent_id, entity_id)

    async def _finalize_action_replay_hit(
        self,
        hit: ActionReplayOutcome,
        conversation_id: str,
        user_text: str,
        span_collector,
        *,
        task: IngressTask | None = None,
    ) -> dict[str, Any]:
        return await self._cache_orchestrator.finalize_action_replay_hit(
            hit,
            conversation_id,
            user_text,
            span_collector,
            task=task,
        )

    async def _store_after_dispatch(
        self,
        *,
        user_text: str,
        language: str,
        target_agent: str,
        condensed_task: str,
        confidence: float | None,
        speech: str,
        original_response_text: str = "",
        action_executed,
        has_error: bool,
        task: IngressTask | None = None,
        merged_multi_agent: bool = False,
        used_origin_context: bool = False,
    ) -> tuple[bool, bool]:
        return await self._cache_orchestrator.store_after_dispatch(
            user_text=user_text,
            language=language,
            target_agent=target_agent,
            condensed_task=condensed_task,
            confidence=confidence,
            speech=speech,
            original_response_text=original_response_text,
            action_executed=action_executed,
            has_error=has_error,
            task=task,
            merged_multi_agent=merged_multi_agent,
            used_origin_context=used_origin_context,
        )

    async def _get_bool_setting(self, key: str, default: bool) -> bool:
        return await self._cache_orchestrator._get_bool_setting_impl(key, default)

    async def _create_trace(
        self,
        span_collector,
        conversation_id: str,
        user_text: str,
        speech: str,
        target_agent: str,
        confidence: float | None,
        condensed_task: str,
        classifications: list[tuple[str, str, float | None]],
        turns: list[dict[str, Any]],
        *,
        task_context: TaskContext | None = None,
        voice_followup: bool = False,
    ) -> None:
        """Create a trace summary from span data.

        FLOW-CTX-1 (0.18.6): ``task_context`` carries device/area
        identity so the trace row can record which satellite spoke.
        """
        try:
            from app.analytics.tracer import create_trace_summary

            classify_duration = None
            cache_hit_type = None
            for s in span_collector.get_spans():
                if s.get("span_name") == "classify" and classify_duration is None:
                    classify_duration = s.get("duration_ms")
                if s.get("span_name") == "cache_lookup":
                    cache_hit_type = (s.get("metadata") or {}).get("hit_type")
            agents = list({s.get("agent_id") for s in span_collector.get_spans() if s.get("agent_id")})
            if "orchestrator" not in agents:
                agents.insert(0, "orchestrator")
            # Finalize-time identity: the prelude has already joined the
            # speaker and requester lookups (an action-cache replay only reads
            # the warm person map), so this is the resolved name (HA person,
            # else identified voice speaker) with the name's own source. The
            # personalization source is stored separately: an HA user without
            # a person entity plus a voice match is named by voice but
            # personalized as the HA user.
            identity = requester_identity(task_context) if task_context is not None else None
            identity_source = personalization_user_id(task_context)[1] if task_context is not None else None
            await create_trace_summary(
                trace_id=span_collector.trace_id,
                conversation_id=conversation_id,
                user_input=user_text,
                final_response=speech,
                routing_agent=target_agent,
                routing_confidence=confidence,
                routing_duration_ms=classify_duration,
                condensed_task=condensed_task,
                agents=agents,
                source=getattr(span_collector, "source", "api"),
                agent_instructions={aid: ctask for aid, ctask, _ in classifications}
                if len(classifications) > 1
                else None,
                conversation_turns=turns,
                device_id=getattr(task_context, "device_id", None),
                area_id=getattr(task_context, "area_id", None),
                device_name=getattr(task_context, "device_name", None),
                area_name=getattr(task_context, "area_name", None),
                voice_followup=voice_followup,
                cache_hit_type=cache_hit_type,
                user_name=identity[0] if identity else None,
                user_name_source=identity[1] if identity else None,
                identity_source=identity_source,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Failed to create trace summary", exc_info=True)

    # ---------------------------------------------------------------
    # P1-1 (0.18.x): Unified pipeline entry point.
    #
    # ``handle_task`` and ``handle_task_stream`` are kept as the
    # public surface (BaseAgent contract / A2A transport entry).
    # Both delegate to ``_run_pipeline`` which selects between the
    # non-streaming and streaming impls. The pipeline bodies live in
    # ``_handle_task_impl`` (prelude + ``_dispatch_and_finalize``) and
    # ``_handle_task_stream_impl``; the streaming impl hands multi-agent
    # and sequential-send turns to ``_dispatch_and_finalize`` with its
    # own prelude result, so the prelude runs exactly once per turn.
    # ---------------------------------------------------------------

    def _pipeline_resolve_conversation_id(self, task: IngressTask | BackgroundTask) -> tuple[str, str]:
        """Cheap prelude half: conversation_id (with uuid fallback) and the
        request/context language. No I/O.

        The generated fallback id is written back onto the task once, so
        every later read (turn store, pending question, classification,
        dispatch envelopes) sees the same id.

        P3 prelude reorder: language auto-detection (langdetect) and the
        conversation-turn prefetch only run after a cache miss, so the
        action-cache-hit path skips both.
        """
        conversation_id = task.conversation_id
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
            task.conversation_id = conversation_id
            logger.debug("No conversation_id from HA, generated fallback: %s", conversation_id)
        context_language = (task.context.language if task.context else None) or "en"
        return conversation_id, context_language

    async def _pipeline_resolve_conversation_and_language(
        self, task: IngressTask | BackgroundTask
    ) -> tuple[str, str, list]:
        """Full language resolution: prefetch the conversation turns and run
        language detection (settings override > auto-detect > turns-detect >
        fallback).

        Shared prelude between :meth:`_handle_task_impl` and
        :meth:`_handle_task_stream_impl`. P3: invoked only after a cache
        miss -- the returned ``lang_turns`` are then threaded into
        ``classify`` and reused for the dispatch context, so the turn list
        is fetched exactly once per turn.
        """
        conversation_id, context_language = self._pipeline_resolve_conversation_id(task)
        if self._is_background_turn(task):
            return conversation_id, context_language, []
        # DP-4: background turns returned above; only IngressTask reaches text reads.
        task = cast(IngressTask, task)
        user_text = task.description
        # Follow-up signal: single-shot consume of the pending clarifying
        # question from the previous turn. Aborts, topic changes, and
        # answers each consume the entry exactly once; the next question
        # turn re-sets it at finalization.
        # Stateless AI-task turns never consume (or answer) a pending
        # question that belongs to an interactive conversation.
        pending = (
            None
            if source_is_stateless_task(task.context.source if task.context else None)
            else self._conversation_manager.pop_pending_question(conversation_id)
        )
        if pending and task.context is not None:
            task.context.pending_question = pending["question"]
            task.context.is_followup = True
        lang_turns = await self._get_turns(conversation_id)
        # ENTITY_RES_REDESIGN Phase 6: attach anaphora recency hints (most
        # recent first) to the task context so every dispatch-envelope
        # build downstream can copy them onto the agent-bound TaskContext.
        if task.context is not None:
            last_entities = await self._conversation_manager.get_last_entities(conversation_id)
            task.context.last_entities = [LastEntity(**e) for e in last_entities]
        detected_language = await self._resolve_language(user_text, context_language, turns=lang_turns)
        return conversation_id, detected_language, lang_turns

    async def _explicit_cache_language(self, context_language: str) -> str:
        """Language for the pre-detection cache-replay lookup (P3).

        Cache keys embed the language (``make_text_id`` hashes
        ``(normalized_text, language)``). The replay lookup runs BEFORE
        auto-detection now, so it uses the explicit language: the manual
        ``language`` setting when the operator pinned one, else the
        request/context language. Entries stored under an auto-detected
        language that differs from the explicit one are unreachable by
        this lookup -- an accepted cold-cache cost in exchange for
        skipping langdetect and the turn prefetch on cache hits.
        """
        setting = ""
        try:
            setting = await SettingsRepository.get_value("language", "auto")
        except asyncio.CancelledError:
            raise
        except Exception:
            # Degrade to the request language -- the post-miss
            # `_resolve_language` performs the authoritative read anyway.
            logger.debug("language setting read failed, using request language", exc_info=True)
        if setting and setting != "auto":
            return setting
        return context_language or "en"

    async def _run_pipeline_prelude(
        self,
        task: IngressTask | BackgroundTask,
        *,
        pre_classified: tuple[list[tuple[str, str, float | None]], bool] | None = None,
        classify_reason: str | None = None,
        allow_classify_cache_lookup: bool = False,
        extended_metadata: bool = False,
        publish_events: bool = False,
        filler_slot: _FillerSlot | None = None,
    ) -> PipelinePreludeResult:
        """Shared prelude: check background/cache, then resolve language and classify.

        Encapsulates the logic that was duplicated between
        :meth:`_handle_task_impl` and :meth:`_handle_task_stream_impl`.
        When ``early_exit`` is not ``None`` the caller must short-circuit.

        ``filler_slot`` is passed by the streaming impl only: on a cache miss
        it receives a speculative filler-generation task that overlaps
        classification (the non-streaming path never starts one). The caller
        owns the task and cancels it on every exit.

        P3 prelude reorder: the cache replay runs BEFORE language
        detection / turn prefetch, so action-cache hits skip ``langdetect``
        and the turn fetch. The replay lookup uses the explicit language
        (settings override or request language -- cache keys embed the
        language, see :meth:`_explicit_cache_language`).
        """
        conversation_id, context_language = self._pipeline_resolve_conversation_id(task)
        # Voice enrollment: a satellite turn whose voice session started while
        # an enrollment was armed is only a sample. It gets a fixed reply
        # before anything else runs -- no approval, cache, filler, speaker
        # lookup, memory, classification, dispatch, turn store or trace.
        enrollment_exit = (
            None
            if self._is_background_turn(task)
            else await handle_enrollment_turn(conversation_id, context_language, task.span_collector)
        )
        if enrollment_exit is not None:
            return PipelinePreludeResult(
                conversation_id=conversation_id,
                detected_language=context_language,
                lang_turns=[],
                span_collector=task.span_collector,
                classifications=[],
                routing_cached=False,
                target_agent="orchestrator",
                condensed_task="",
                confidence=None,
                used_origin_context=False,
                early_exit={"_exit_type": "enrollment", **enrollment_exit},
            )
        # Satellite origin: a turn carrying only device_id gets the device's
        # registry area (and device name) before cache replay, routing and
        # dispatch read the context. An explicit request area_id wins.
        apply_device_origin(task.context)
        span_collector = task.span_collector
        if span_collector is not None and task.context is not None:
            # Request context on the root span: the (mapped) HA user id, or
            # None, so user mapping is verifiable from any trace.
            record_request_attribute(span_collector, "user_id", task.context.user_id)
            # Personalization identity source ("ha" | "voice" | "none");
            # refined after the speaker join on the cache-miss path.
            record_request_attribute(span_collector, "identity_source", personalization_user_id(task.context)[1])

        if self._is_background_turn(task):
            result = await self._handle_background_turn(task)
            background_exit: dict[str, Any] = {
                "_exit_type": "background_turn",
                "speech": result.get("speech", ""),
                "routed_to": "orchestrator",
                "action_executed": result.get("action_executed"),
                "voice_followup": False,
                "error": result.get("error"),
            }
            if result.get("delivery"):
                # Delivery outcome for the timer scheduler (an unreachable HA is retried).
                background_exit["delivery"] = result["delivery"]
            return PipelinePreludeResult(
                conversation_id=conversation_id,
                detected_language=context_language,
                lang_turns=[],
                span_collector=span_collector,
                classifications=[],
                routing_cached=False,
                target_agent="orchestrator",
                condensed_task="",
                confidence=None,
                used_origin_context=False,
                early_exit=background_exit,
            )

        # DP-4: background turns early-exited above; only IngressTask reaches text reads.
        task = cast(IngressTask, task)
        user_text = task.description

        # Wake-word-only turn (``TaskContext.wake_word_only``, set by the
        # conversation routes from ``voice.wake_words``): nothing was asked,
        # so finalize as noise before approval, cache and classification --
        # no LLM call, no speaker or memory lookup. A pending approval or
        # clarifying question stays armed (nothing consumed it).
        if task.context is not None and task.context.wake_word_only:
            discard_pending_speaker(conversation_id)
            record_request_attribute(span_collector, "noise_reason", NOISE_REASON_WAKE_WORD_ONLY)
            logger.debug("Wake-word-only turn finalized as noise without classification (%s)", conversation_id)
            return PipelinePreludeResult(
                conversation_id=conversation_id,
                detected_language=context_language,
                lang_turns=[],
                span_collector=span_collector,
                classifications=[(NOISE_AGENT, user_text, 1.0)],
                routing_cached=False,
                target_agent=NOISE_AGENT,
                condensed_task=user_text,
                confidence=1.0,
                used_origin_context=False,
            )

        # Freeze the owner before even peeking at a pending approval or question.
        # The same bounded lookup supplies the later speaker trace. All exits,
        # including a cache hit and cancellation during the peek, release it.
        speaker_lookup = start_speaker_lookup(task, conversation_id, span_collector)
        try:
            identity = current_identity()
            if identity is not None and speaker_lookup is not None:
                identity.speaker_profile_id = await speaker_lookup.peek_profile_id(SPEAKER_SCOPE_WAIT_S)
                if identity.speaker_profile_id is None and speaker_lookup.pending:
                    identity.isolate()
            return await self._run_foreground_prelude(
                task,
                conversation_id,
                context_language,
                speaker_lookup,
                pre_classified=pre_classified,
                classify_reason=classify_reason,
                allow_classify_cache_lookup=allow_classify_cache_lookup,
                extended_metadata=extended_metadata,
                publish_events=publish_events,
                filler_slot=filler_slot,
            )
        finally:
            await _cancel_speaker_lookup(speaker_lookup)

    async def _run_foreground_prelude(
        self,
        task: IngressTask,
        conversation_id: str,
        context_language: str,
        speaker_lookup: PendingSpeakerLookup | None,
        *,
        pre_classified: tuple[list[tuple[str, str, float | None]], bool] | None,
        classify_reason: str | None,
        allow_classify_cache_lookup: bool,
        extended_metadata: bool,
        publish_events: bool,
        filler_slot: _FillerSlot | None,
    ) -> PipelinePreludeResult:
        """Resolve approvals, caches and classification within the bound conversation."""
        user_text = task.description
        span_collector = task.span_collector
        identity = current_identity()
        # A late match may still be traced at join, but must never bring private
        # context into a turn whose history and pending state were read anonymously.
        scoped_lookup = speaker_lookup if identity is None or identity.speaker_profile_id is not None else None
        # Sensitive-action approval: an answer to a pending approval question
        # is judged on the verbatim user text BEFORE cache replay and
        # classification (a condensed task would paraphrase a bare "yes").
        approval_exit = await handle_pending_approval(self, task, conversation_id, user_text, span_collector)
        if approval_exit is not None:
            return PipelinePreludeResult(
                conversation_id=conversation_id,
                detected_language=context_language,
                lang_turns=[],
                span_collector=span_collector,
                classifications=[],
                routing_cached=False,
                target_agent=str(approval_exit.get("routed_to") or ""),
                condensed_task="",
                confidence=None,
                used_origin_context=False,
                early_exit={"_exit_type": "approval", **approval_exit},
            )

        await bind_preferences(task.context, scoped_lookup)
        cache_language = await self._explicit_cache_language(context_language)
        # Follow-up signal: while a clarifying question is pending, the
        # answer turn must not be served from the action cache -- it has to
        # reach classification so the answer merges with the earlier
        # request. Non-consuming peek: the single-shot pop runs later in
        # _pipeline_resolve_conversation_and_language.
        pending_question_active = self._conversation_manager.has_pending_question(conversation_id)
        if pending_question_active:
            logger.debug("Skipping action-cache replay: pending clarifying question for %s", conversation_id)
        # Stateless AI-task turns never read the action or routing cache:
        # their instructions are automation prompts, not user phrasings.
        stateless_task = source_is_stateless_task(task.context.source if task.context else None)
        # A skipped lookup is traced as cache_lookup hit_type="skipped" with
        # this reason (never a null cache_hit_type).
        cache_skip_reason: str | None = None
        if pre_classified is not None:
            cache_skip_reason = "pre_classified"
        elif pending_question_active:
            cache_skip_reason = "pending_question"
        elif stateless_task:
            cache_skip_reason = "stateless_task"
        cache_replay = await self._pipeline_director.run_cache_replay(
            task,
            user_text,
            cache_language,
            span_collector,
            skip_lookup=cache_skip_reason is not None,
            skip_reason=cache_skip_reason,
        )
        if cache_replay.action_replay is not None:
            # Trace-only name from the warm person map. A replay uses the
            # conversation scope but never joins for speaker personalization.
            _attach_cached_requester_person(task, self._ha_client, span_collector)
            replay = await self._finalize_action_replay_hit(
                cache_replay.action_replay,
                conversation_id,
                user_text,
                span_collector,
                task=task,
            )
            return PipelinePreludeResult(
                conversation_id=conversation_id,
                detected_language=context_language,
                lang_turns=[],
                span_collector=span_collector,
                classifications=[],
                routing_cached=False,
                target_agent="",
                condensed_task="",
                confidence=None,
                used_origin_context=False,
                early_exit={
                    "_exit_type": "cache_replay",
                    **replay,
                },
            )

        # Cache miss: pay language detection and the (single) turn prefetch.
        conversation_id, detected_language, lang_turns = await self._pipeline_resolve_conversation_and_language(task)

        # Speculative filler start (streaming only): the filler LLM call
        # overlaps classification instead of starting at dispatch. The target
        # agent is unknown yet, so the filler prompt's generic fallback
        # applies. The settings reads are TTL-cached; after routing the
        # stream impl reuses the task for a filler-eligible target and
        # cancels it otherwise. The filler is still pushed only after routing.
        if (
            filler_slot is not None
            and filler_slot.generation is None
            and source_allows_filler(task.context.source if task.context else None)
            and await self._should_start_speculative_filler()
        ):
            filler_language = detected_language
            filler_slot.generation = FillerGeneration(
                lambda: self._invoke_filler_agent(user_text, "", filler_language),
                t0=filler_slot.t0,
                speculative=True,
            )

        # Requesting person: the request's HA user -> person.* name, looked
        # up (cached, bounded) alongside classification and joined with the
        # speaker before dispatch. Wording only -- never visibility or auth.
        requester_lookup = _start_requester_lookup(task, self._ha_client)

        # True when the turn carries origin context. It does NOT decide the
        # action-cache binding: CacheOrchestrator._origin_area_binding derives
        # global vs area-bound from the executed entity's area.
        used_origin_context = bool(task and task.context and (task.context.area_id or task.context.device_id))

        # Routing-cache hit: classification is skipped for this agent; the
        # served entry id is threaded onto the prelude result so a FAILED
        # cached-agent turn can invalidate the entry at finalization (R-B).
        routing_skip = cache_replay.routing_skip

        # Session memory: overlap the memory search with the classification
        # LLM call on the cache-miss path (action-cache replays early-exit
        # above and never pay the embed cost -- D6). Read-only; failures and
        # slow searches never block dispatch (see _resolve_memory_context).
        # The memory_retrieval span task opens with the search and closes
        # when _resolve_memory_context (or its abandon done-callback)
        # resolves the span state. Flush boundary: an abandoned best-effort
        # search finishing after the collector flushed produces no span
        # (silently dropped), by design.
        memory_task: asyncio.Task | None = None
        memory_span_state: dict[str, Any] | None = None
        memory_span_task: asyncio.Task | None = None
        # Everything awaited between starting the speaker / requester lookups
        # and joining them runs under handlers that cancel both lookups, so
        # no exit path leaves one running.
        try:
            memory_service = None if identity and identity.isolated_turn else get_memory_service()
            if stateless_task:
                # Stateless AI-task turns carry automation prompts, not
                # conversation: past sessions must never steer them. The
                # skip is traced only where a search would have run.
                if memory_service is not None and await memory_service.is_enabled():
                    await _record_memory_retrieval_skipped(span_collector, MEMORY_SKIP_STATELESS_TASK)
                memory_service = None
            if memory_service is not None and await memory_service.is_enabled():
                # Personalization identity for the memory bucket: the request's HA
                # user, else (when a speaker lookup is pending) the HA user linked
                # to a voice-identified speaker, resolved before the search.
                memory_user_id, identity_source = personalization_user_id(task.context)
                # ``search_user_id`` is the personalization user the search
                # used (refined by the voice path); ``search_info`` receives
                # the effective scope from the search itself.
                memory_span_state = {
                    "resolved": asyncio.Event(),
                    "metadata": {"identity_source": identity_source, "search_user_id": memory_user_id},
                    "search_info": {},
                }
                if memory_user_id is None and scoped_lookup is not None:
                    memory_search = _search_memory_after_speaker(
                        memory_service, user_text, conversation_id, scoped_lookup, memory_span_state
                    )
                else:
                    memory_search = memory_service.search(
                        user_text,
                        memory_user_id,
                        current_conversation_id=conversation_id,
                        search_info=memory_span_state["search_info"],
                    )
                memory_task = asyncio.create_task(memory_search)
                memory_span_task = asyncio.create_task(
                    _trace_memory_retrieval(memory_task, span_collector, memory_span_state)
                )

            # Speaker change: the turns of another identified speaker never
            # steer routing or the agent (see app.agents.turn_scope).
            lang_turns = await self._scope_turns_to_speaker(
                task, conversation_id, lang_turns, speaker_lookup, span_collector
            )

            if publish_events and self._event_bus is not None:
                await self._event_bus.publish(
                    "pipeline.pre_classify", {"task": task, "user_text": user_text, "language": detected_language}
                )

            topic = None
            if pre_classified is None and routing_skip is None and not pending_question_active:
                topic = await self._speaker_topics.lookup(
                    task.context, scoped_lookup, lang_turns, conversation_id=conversation_id
                )
            token = classification_topic.set(topic)
            try:
                (
                    classifications,
                    routing_cached,
                    target_agent,
                    condensed_task,
                    confidence,
                ) = await self._pipeline_director.run_classification(
                    task,
                    user_text,
                    detected_language,
                    span_collector,
                    pre_classified=pre_classified,
                    routing_skip=routing_skip,
                    compound_bypass=cache_replay.compound_bypass,
                    extended_metadata=extended_metadata,
                    classify_reason=classify_reason,
                    allow_classify_cache_lookup=allow_classify_cache_lookup,
                    prefetched_turns=lang_turns,
                    pending_question=task.context.pending_question if task.context else None,
                )
            finally:
                classification_topic.reset(token)
            if topic and topic.used and task.context:
                # Context-dependent turns already bypass both shared cache writes.
                task.context.is_followup = True
                task.context.topic_continuation = True
                record_request_attribute(span_collector, "topic_continuation", True)
        except _RecoverableClassificationError as exc:
            await _cancel_requester_lookup(requester_lookup)
            # Never abandon the detached memory overlap task: read-only,
            # safe to cancel.
            # Cancelling it makes the span task's shield await raise
            # CancelledError, closing the memory_retrieval span with
            # cancelled=True; the span task then finishes on its own.
            if memory_task is not None and not memory_task.done():
                memory_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await memory_task
            # Defensive: consume the span task too (normally it already
            # finished when memory_task unwound).
            if memory_span_task is not None and not memory_span_task.done():
                memory_span_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await memory_span_task
            # The English system line is rendered in the turn language by
            # the mediation LLM (English when that call fails).
            localized_message = await self._mediation.localize_message(
                exc.message, detected_language, span_collector=span_collector
            )
            return PipelinePreludeResult(
                conversation_id=conversation_id,
                detected_language=detected_language,
                lang_turns=lang_turns,
                span_collector=span_collector,
                classifications=[],
                routing_cached=False,
                target_agent="orchestrator",
                condensed_task="",
                confidence=None,
                used_origin_context=used_origin_context,
                early_exit={
                    "_exit_type": "classification_error",
                    "speech": localized_message,
                    "routed_to": "orchestrator",
                    "action_executed": None,
                    "voice_followup": False,
                    "error": {
                        "code": exc.code,
                        "message": exc.message,
                        "recoverable": True,
                    },
                },
            )
        except BaseException:
            await _cancel_requester_lookup(requester_lookup)
            raise

        try:
            await _resolve_memory_context(task, memory_task, memory_service, span_state=memory_span_state)
            if speaker_lookup is not None:
                await speaker_lookup.join()
                if task.context is not None:
                    if scoped_lookup is None:
                        task.context.speaker = None
                    record_request_attribute(
                        span_collector, "identity_source", personalization_user_id(task.context)[1]
                    )
            await _attach_requester_person(task, requester_lookup, span_collector)
        except BaseException:
            await _cancel_requester_lookup(requester_lookup)
            raise
        await prepare_preferences(
            classifications,
            user_text,
            live=pre_classified is None and routing_skip is None and not routing_cached,
        )
        self._drop_stale_followup_context(task, conversation_id, classifications)

        logger.debug(
            "Routed to %s (%s): %s (conversation=%s)",
            target_agent,
            f"{confidence * 100:.0f}%" if confidence is not None else "unknown",
            condensed_task[:80],
            conversation_id,
        )

        if publish_events and self._event_bus is not None:
            await self._event_bus.publish(
                "pipeline.post_classify",
                {
                    "task": task,
                    "classifications": classifications,
                    "target_agent": target_agent,
                    "condensed_task": condensed_task,
                    "confidence": confidence,
                },
            )

        return PipelinePreludeResult(
            conversation_id=conversation_id,
            detected_language=detected_language,
            lang_turns=lang_turns,
            span_collector=span_collector,
            classifications=classifications,
            routing_cached=routing_cached,
            target_agent=target_agent,
            condensed_task=condensed_task,
            confidence=confidence,
            used_origin_context=used_origin_context,
            routing_entry_id=(routing_skip.entry_id or None) if routing_skip is not None else None,
        )

    async def _scope_turns_to_speaker(
        self,
        task: IngressTask,
        conversation_id: str,
        turns: list[dict[str, Any]],
        speaker_lookup: PendingSpeakerLookup | None,
        span_collector: Any,
    ) -> list[dict[str, Any]]:
        """Hide another identified speaker's turns before classification.

        Peeks at the voice speaker (bounded by ``SPEAKER_SCOPE_WAIT_S``). On a
        confident speaker change the other speaker's exchanges are dropped
        from the turns used for routing and agent context, the anaphora
        recency hints of the conversation are cleared and a clarifying
        question asked to the other speaker no longer counts as pending for
        this turn. Without an identified current speaker the turns are
        returned unchanged.
        """
        if speaker_lookup is None or not turns:
            return turns
        identity = current_identity()
        current = (
            identity.speaker_profile_id
            if identity is not None
            else await speaker_lookup.peek_profile_id(SPEAKER_SCOPE_WAIT_S)
        )
        scope = scope_turns_to_speaker(turns, current)
        if not scope.speaker_changed:
            return turns
        ctx = task.context
        dropped_pending = False
        if ctx is not None:
            ctx.last_entities = []
            if ctx.pending_question:
                ctx.pending_question = None
                ctx.is_followup = False
                self._conversation_manager.forget_popped_pending(conversation_id)
                dropped_pending = True
        async with _optional_span(span_collector, "turn_scope", agent_id="orchestrator") as span:
            span["metadata"].update(
                {
                    "speaker_changed": True,
                    "previous_speaker_profile_id": scope.previous_speaker_profile_id,
                    "speaker_profile_id": current,
                    "dropped_turns": scope.dropped_turns,
                    "kept_turns": len(scope.turns),
                    "dropped_pending_question": dropped_pending,
                }
            )
        logger.debug(
            "Speaker change in conversation %s (%s -> %s): dropped %d turn(s)",
            conversation_id,
            scope.previous_speaker_profile_id,
            current,
            scope.dropped_turns,
        )
        return scope.turns

    def _drop_stale_followup_context(
        self,
        task: IngressTask,
        conversation_id: str,
        classifications: list[tuple[str, str, float | None]],
    ) -> None:
        """Clear the follow-up signal when the turn left the asking agent.

        Answers to a pending question are pinned to the asking agent during
        classification. When the classifier routed the turn elsewhere (a
        clearly new request), the other agent must not receive the stale
        question as ``pending_question``/``is_followup``.
        """
        ctx = task.context
        if ctx is None or not ctx.pending_question:
            return
        asking = self._conversation_manager.popped_pending_agent(conversation_id)
        if not asking:
            return
        asking_agents = {part.strip() for part in asking.split(",") if part.strip()}
        routed = {agent_id for agent_id, _, _ in classifications}
        if asking_agents & routed:
            return
        logger.debug(
            "Turn routed to %s instead of asking agent %s; dropping follow-up context",
            sorted(routed),
            asking,
        )
        ctx.pending_question = None
        ctx.is_followup = False

    @staticmethod
    def _pipeline_record_classify_span(
        span,
        classifications: list[tuple[str, str, float | None]],
        user_text: str,
        condensed_task: str,
        confidence: float | None,
        routing_cached: bool,
        *,
        extended_metadata: bool = False,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Populate the ``classify`` span metadata block.

        Both pipeline impls record the same six base keys; only the
        non-streaming impl additionally records ``all_classifications``
        when more than one classification is returned. ``extended_metadata``
        opts into that extra key. Default ``False`` preserves the
        existing streaming behaviour exactly. Behaviour-preserving
        helper extracted in P1-1 iter 3.
        """
        span["metadata"]["target_agent"] = ", ".join(a for a, _, _ in classifications)
        span["metadata"]["user_input"] = user_text
        span["metadata"]["condensed_task"] = condensed_task
        span["metadata"]["confidence"] = confidence
        span["metadata"]["routing_cached"] = routing_cached
        span["metadata"]["multi_agent"] = len(classifications) > 1
        if extended_metadata and len(classifications) > 1:
            span["metadata"]["all_classifications"] = {
                a: {"task": t[:300], "confidence": c} for a, t, c in classifications
            }
        if extra_metadata:
            span["metadata"].update(extra_metadata)

    async def _prepare_mediation_inputs(
        self,
        task: IngressTask,
        has_error: bool,
        language: str,
    ) -> tuple[str | None, bool]:
        """Return (reminder_text, allow_organic_followup).

        Stateless AI-task turns get neither: their result feeds an automation.
        """
        reminder_text: str | None = None
        if source_is_stateless_task(task.context.source if task.context else None):
            return None, False
        if self._calendar_injector is not None and not has_error:
            try:
                reminder_text = await self._calendar_injector.inject_reminders(
                    utterance=task.description,
                    device_id=task.context.device_id if task.context else None,
                    area_id=task.context.area_id if task.context else None,
                    user_id=personalization_user_id(task.context)[0],
                    identity_source=personalization_user_id(task.context)[1],
                    language=(task.context.language if task.context else language) or language,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Calendar reminder injection failed", exc_info=True)

        allow_organic_followup = await self._roll_organic_followup(task, has_error=has_error)
        return reminder_text, allow_organic_followup

    async def _roll_organic_followup(self, task: IngressTask, *, has_error: bool) -> bool:
        """Decide whether mediation or the merge may add a closing follow-up question this turn.

        Only successful ``ha`` turns roll ``orchestrator.organic_followup_probability``
        (when ``orchestrator.organic_followup_enabled``); stateless AI-task
        turns and an armed voice enrollment never get one.
        """
        if source_is_stateless_task(task.context.source if task.context else None):
            return False
        allow_organic_followup = False
        if task.context and task.context.source == "ha" and not has_error:
            try:
                enabled_raw = await SettingsRepository.get_value("orchestrator.organic_followup_enabled", "false")
                if (enabled_raw or "false").lower() == "true":
                    raw_p = await SettingsRepository.get_value("orchestrator.organic_followup_probability", "0.08")
                    p = float(raw_p or "0.08")
                    allow_organic_followup = random.random() < p
            except (TypeError, ValueError):
                pass
        if allow_organic_followup:
            # An armed voice enrollment must not get a closing invitation question.
            allow_organic_followup = await organic_followup_allowed(task.span_collector)
        return allow_organic_followup

    @staticmethod
    def _seed_return_span(ret_span: dict, from_agent: str, agent_response: str, speech_source: str | None) -> None:
        """Common ``return`` span fields; ``_finalize_post_mediation`` adds the outcome and store decision."""
        ret_span["metadata"]["from_agent"] = from_agent
        ret_span["metadata"]["agent_response"] = agent_response
        if speech_source:
            ret_span["metadata"]["speech_source"] = speech_source

    async def _finalize_post_mediation(
        self,
        *,
        task: IngressTask,
        user_text: str,
        target_agent: str,
        confidence: float | None,
        condensed_task: str,
        mediated_speech: str,
        original_speech: str,
        action_executed,
        has_error: bool,
        span_collector,
        conversation_id: str,
        language: str,
        turns: list,
        classifications: list[tuple[str, str, float | None]],
        voice_followup_requested: bool,
        mediated_followup: bool = False,
        followup_choices: tuple[str, ...] = (),
        routed_to: str | None = None,
        skip_response_cache: bool = False,
        used_origin_context: bool = False,
        routing_entry_id: str | None = None,
        ret_span: dict | None = None,
        canned_code: str | None = None,
        visual_response: WeatherForecast | None = None,
    ) -> tuple[str, bool]:
        """Run post-mediation finalization: merge voice followup, store cache/turn/trace.

        ``canned_code`` marks an orchestrator-generated failure line (see
        ``dispatch_manager.canned_result``). For retryable codes (no agent
        consumed the turn) the clarifying question popped by the prelude is
        re-armed so the user can answer it again.
        """
        if routed_to is None:
            routed_to = target_agent
        cache_stored_action = False
        cache_stored_routing = False
        cache_stored_response = False

        speech = mediated_speech
        source = task.context.source if task.context else None
        # Stateless AI-task turns never arm (or re-arm) a pending question.
        followup_question = bool(voice_followup_requested or mediated_followup) and not source_is_stateless_task(source)
        # Follow-up signal: the finalization funnel is the single point
        # reached by streaming, non-streaming, and sequential-send, so the
        # pending-question state is set exactly once here when the spoken
        # answer was a clarifying question. Text-only sources keep the
        # pending question (the typed answer is still a follow-up) but never
        # request a voice follow-up.
        if followup_question:
            choices = spoken_choices(speech, followup_choices) if voice_followup_requested and followup_choices else ()
            if choices:
                self._conversation_manager.set_pending_question(conversation_id, speech, routed_to, choices=choices)
            else:
                self._conversation_manager.set_pending_question(conversation_id, speech, routed_to)
        elif canned_code in RETRYABLE_CANNED_CODES and not source_is_stateless_task(source):
            self._conversation_manager.restore_pending_question(conversation_id)
        voice_followup_effective = await resolve_voice_followup(
            followup_question,
            source,
            span_collector=span_collector,
            span_metadata=ret_span["metadata"] if ret_span is not None else None,
        )
        if ret_span is not None:
            ret_span["metadata"]["final_response"] = speech
            ret_span["metadata"]["mediated"] = speech != original_speech
            ret_span["metadata"]["voice_followup"] = voice_followup_effective
        # R-B (ENTITY_RESOLUTION_REWORK): the served routing-cache entry sent
        # this turn to the cached agent; when that turn failed (no action or
        # a failed action) the entry is poison -- invalidate it so the next
        # identical phrasing re-classifies via LLM. ``has_error`` is too
        # narrow here; the action_executed signal is the reliable one.
        # This MUST run before _store_after_dispatch: a poisoned turn may not
        # store a fresh routing row for the same phrasing, otherwise the cache
        # re-poisons itself in the very turn that invalidated the served entry
        # (observed live: misrouted command -> refusal statement -> routing
        # re-stored -> same misroute on the next attempt).
        # A clarifying question from the routed agent ("which light?") is not a
        # routing failure: the served entry stays, but the turn still stores
        # nothing (no verified action).
        clarifying_question = bool(voice_followup_requested)
        served_entry_poisoned = False
        if routing_entry_id:
            ae = action_executed.model_dump() if hasattr(action_executed, "model_dump") else action_executed
            if not isinstance(ae, dict) or not ae.get("success"):
                served_entry_poisoned = True
                await self._cache_orchestrator.invalidate_served_routing(
                    routing_entry_id,
                    reason="cached_agent_turn_failed",
                    clarifying_question=clarifying_question,
                )
                if ret_span is not None:
                    ret_span["metadata"]["routing_cache_invalidated"] = not clarifying_question
        if (
            not skip_response_cache
            and target_agent not in (CANCEL_INTERACTION_AGENT, NOISE_AGENT)
            and not served_entry_poisoned
        ):
            cache_stored_action, cache_stored_routing = await self._store_after_dispatch(
                user_text=user_text,
                language=language,
                target_agent=target_agent,
                condensed_task=condensed_task,
                confidence=confidence,
                speech=speech,
                original_response_text=original_speech,
                action_executed=action_executed,
                has_error=has_error,
                task=task,
                merged_multi_agent=False,
                used_origin_context=used_origin_context,
            )
            cache_stored_response = cache_stored_action
        if ret_span is not None:
            ret_span["metadata"]["cache_stored_action"] = cache_stored_action
            ret_span["metadata"]["cache_stored_response"] = cache_stored_response
            ret_span["metadata"]["cache_stored_routing"] = cache_stored_routing
        # Never copy preference management into passive recall or cross-room topics.
        preferences = current_preferences()
        if not (preferences and preferences.manage):
            # Keep the resolved question across another room change even if the answer omits the subject.
            topic_question = condensed_task if task.context and task.context.topic_continuation else user_text
            # Only the agent's original answer is portable. Mediation can add personal reminders.
            self._speaker_topics.record(
                task.context,
                topic_question,
                original_speech,
                conversation_id=conversation_id,
                agent_id=routed_to,
                action=action_executed,
                complete=bool(
                    len(classifications) == 1
                    and target_agent == routed_to
                    and confidence != 0
                    and not (has_error or canned_code or followup_question)
                ),
            )
            resolved_entities = await extract_resolved_entities(action_executed, getattr(self, "_entity_index", None))
            await self._store_turn(
                conversation_id,
                user_text,
                speech,
                agent_id=routed_to,
                resolved_entities=resolved_entities,
                user_id=task.context.user_id if task.context else None,
                language=language,
                source=source,
                memory_user_id=personalization_user_id(task.context)[0],
                speaker_profile_id=speaker_profile_id(task.context),
            )
        if span_collector:
            await self._create_trace(
                span_collector,
                conversation_id,
                user_text,
                speech,
                target_agent,
                confidence,
                condensed_task,
                classifications,
                turns,
                task_context=task.context,
                voice_followup=voice_followup_effective,
            )
        if (
            visual_response is not None
            and self._display_adapter is not None
            and len(classifications) == 1
            and target_agent == routed_to == "climate-agent"
            and not (has_error or canned_code or followup_question or skip_response_cache)
            and speech.strip()
        ):
            self._display_delivery.submit(self._display_adapter, task.context, conversation_id, visual_response)
        return speech, voice_followup_effective

    async def _finalize_single_agent_response(
        self,
        *,
        task: IngressTask,
        user_text: str,
        target_agent: str,
        confidence: float | None,
        condensed_task: str,
        speech: str,
        action_executed,
        has_error: bool,
        span_collector,
        conversation_id: str,
        language: str,
        turns: list,
        classifications: list[tuple[str, str, float | None]],
        voice_followup_requested: bool,
        followup_choices: tuple[str, ...] = (),
        routed_to: str | None = None,
        mediation_agent: str | None = None,
        skip_mediation_on_error: bool = True,
        skip_response_cache: bool = False,
        used_origin_context: bool = False,
        routing_entry_id: str | None = None,
        mediation_inputs: tuple[str | None, bool] | None = None,
        skip_mediation_llm: bool = False,
        canned_code: str | None = None,
        speech_source: str | None = None,
        localize_speech: bool = False,
        verify_unconfirmed: bool = False,
        visual_response: WeatherForecast | None = None,
    ) -> tuple[str, bool]:
        """Run the shared single-agent / sequential-send finalization
        block: open the ``return`` span, mediate the agent speech,
        merge organic / requested voice-followup, store the response
        cache, persist the turn and emit the trace summary. Returns
        ``(final_speech, voice_followup_effective)``.

        Both pipeline impls (single-agent path) executed an almost
        identical sequence here; the only intentional differences were
        (a) the non-streaming pipeline skips mediation when the agent
        already reported an error (``skip_mediation_on_error=True``)
        while the streaming pipeline always mediated, and (b) the
        ``from_agent`` / ``_store_turn`` agent_id tag uses the
        comma-joined ``routed_to`` for sequential-send while streaming
        uses the bare ``target_agent``. Both knobs are explicit
        parameters so callers preserve their prior behaviour exactly.
        Behaviour-preserving helper extracted in P1-1 iter 3.

        Mediation runs whenever the configured personality is set OR a
        calendar reminder applies, so personality is applied to ALL
        system responses (including deterministic executor
        confirmations). ``mediation_inputs`` lets the streaming caller
        pass its pre-dispatch probe result (has_error already applied)
        instead of re-querying the calendar injector.
        ``skip_mediation_llm`` (streamed mediation stalled) uses the
        deterministic fallback instead: the agent speech with the reminder
        appended, no second mediation LLM call.
        ``canned_code`` marks an English orchestrator-generated failure line:
        when no personality mediation runs, it is localized into the turn
        language through the mediation LLM (English if that call fails).
        ``speech_source`` is the agent's ``metadata["speech_source"]`` (trace
        only). ``localize_speech`` marks agent speech that is an English
        executor template: in a non-English turn without personality
        mediation it is localized the same way (original speech on failure).
        ``verify_unconfirmed`` marks agent speech that hedges an action whose
        new state was not confirmed: personality mediation is skipped (a
        rephrasing could turn the hedge into a success claim) and the speech
        is only localized in a non-English turn.
        """
        if routed_to is None:
            routed_to = target_agent
        if mediation_agent is None:
            mediation_agent = target_agent
        original_speech = speech
        async with _optional_span(span_collector, "return", agent_id="orchestrator") as ret_span:
            self._seed_return_span(ret_span, routed_to, speech, speech_source)

            if mediation_inputs is not None:
                # Precomputed by the caller (streaming path probes the
                # reminder before dispatch so the token-relay decision can
                # be made at the first chunk); has_error already applied.
                reminder_text, allow_organic_followup = mediation_inputs
            else:
                reminder_text, allow_organic_followup = await self._prepare_mediation_inputs(
                    task, has_error=has_error, language=language
                )

            # Mediation runs whenever a personality is configured OR a
            # reminder must be woven in -- personality applies to every
            # system response again (deterministic executor confirmations
            # included).
            personality = await self._get_personality_cached()
            # Stateless AI-task turns return the unmediated agent result: no
            # personality rewrite (canned-error localization below still runs).
            stateless_task = source_is_stateless_task(task.context.source if task.context else None)
            should_mediate = (
                not skip_mediation_llm
                and not stateless_task
                and not verify_unconfirmed
                and target_agent not in (CANCEL_INTERACTION_AGENT, NOISE_AGENT)
                and (not has_error or not skip_mediation_on_error)
                and (bool(personality.strip()) or bool(reminder_text))
            )
            if verify_unconfirmed:
                ret_span["metadata"]["mediation_skipped"] = "verify_unconfirmed"
            mediated_followup = False
            if should_mediate:
                speech, mediated_followup = await self._mediate_response(
                    speech,
                    user_text,
                    mediation_agent,
                    language=language,
                    span_collector=span_collector,
                    reminder_text=reminder_text,
                    allow_organic_followup=allow_organic_followup,
                    **mediation_speaker_kwargs(task.context),
                )
                # A mediated [FOLLOWUP] tag only counts when this call allowed
                # an organic follow-up question.
                mediated_followup = mediated_followup and allow_organic_followup
            elif reminder_text:
                # No mediation path -- append reminder directly as fallback
                separator = " " if speech and speech[-1] in ".!?" else ". "
                speech = f"{speech}{separator}{reminder_text}" if speech else reminder_text
            # English executor-template speech: personality mediation already
            # renders the turn language; a reminder-only mediation does not.
            # A stalled mediation provider (skip_mediation_llm) gets no call.
            localize_template = (
                (localize_speech or verify_unconfirmed)
                and not canned_code
                and not skip_mediation_llm
                and not (should_mediate and personality.strip())
                and not is_english_language(language)
            )
            if (canned_code and not should_mediate) or localize_template:
                speech = await self._mediation.localize_message(speech, language, span_collector=span_collector)
                if localize_template:
                    ret_span["metadata"]["speech_localized"] = speech != original_speech

            return await self._finalize_post_mediation(
                task=task,
                user_text=user_text,
                target_agent=target_agent,
                confidence=confidence,
                condensed_task=condensed_task,
                mediated_speech=speech,
                original_speech=original_speech,
                action_executed=action_executed,
                has_error=has_error,
                span_collector=span_collector,
                conversation_id=conversation_id,
                language=language,
                turns=turns,
                classifications=classifications,
                voice_followup_requested=voice_followup_requested,
                followup_choices=followup_choices,
                mediated_followup=mediated_followup,
                routed_to=routed_to,
                skip_response_cache=skip_response_cache,
                used_origin_context=used_origin_context,
                routing_entry_id=routing_entry_id,
                ret_span=ret_span,
                canned_code=canned_code,
                visual_response=None if verify_unconfirmed else visual_response,
            )

    async def _run_pipeline(
        self,
        task: IngressTask | BackgroundTask,
        *,
        streaming: bool,
        _pre_classified: tuple[list[tuple[str, str, float | None]], bool] | None = None,
        _classify_reason: str | None = None,
        _allow_classify_cache_lookup: bool | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Unified pipeline entry.

        When ``streaming`` is ``True`` this yields the same
        ``token``/``done`` chunks as :meth:`_handle_task_stream_impl`.
        When ``streaming`` is ``False`` this yields exactly one
        terminal chunk of the form ``{"done": True, "payload": dict}``
        where ``payload`` is the dict that the non-streaming
        :meth:`_handle_task_impl` would return.

        Note (P3-9, obsolete): the original plan called for
        consolidating the streaming and non-streaming dispatch paths
        into a single coroutine. After P1-1 iterations 1-3 the shared
        helpers (``_dispatch_single``, ``_handle_sequential_send``,
        ``_classify``, ``_finalize_single_agent_response``,
        ``_create_trace``, ``_store_after_dispatch``) already cover all
        non-streaming-specific logic. The streaming impl additionally
        delegates multi-agent and sequential-send back to ``handle_task``
        instead of re-implementing them. The remaining differences are
        the genuine streaming primitives (token-by-token relay and the
        filler/queue race), which P1-1 documented as a "genuine
        architectural difference". P3-9 is therefore considered done by
        P1-1 and intentionally not deduplicated further.
        """
        device_id = task.context.device_id if task.context else None
        user_id = task.context.user_id if task.context else None
        # A stream can hand an already classified request to the plain pipeline.
        # Other turns must never inherit an identity from the caller's context.
        identity = current_identity() if _pre_classified is not None else None
        if identity is None or identity.user_id != user_id:
            identity = ConversationIdentity(user_id)
        if streaming:
            stream = self._handle_task_stream_impl(task)
            try:
                while True:
                    # A consumer can interleave streams or resume in a different task.
                    # Never leave the origin bound across a yield to the transport.
                    with conversation_device(device_id), conversation_identity(identity):
                        chunk = await anext(stream, None)
                    if chunk is None:
                        break
                    yield chunk
            finally:
                with conversation_device(device_id), conversation_identity(identity):
                    await stream.aclose()
            return
        with conversation_device(device_id), conversation_identity(identity):
            result = await self._handle_task_impl(
                task,
                _pre_classified=_pre_classified,
                _classify_reason=_classify_reason,
                _allow_classify_cache_lookup=_allow_classify_cache_lookup,
            )
        yield {"done": True, "payload": result}

    async def handle_task(  # type: ignore[override]  # FLOW_REDEF DP-1: ingress boundary accepts IngressTask | BackgroundTask
        self,
        task: IngressTask | BackgroundTask,
        *,
        _pre_classified: tuple[list[tuple[str, str, float | None]], bool] | None = None,
        _classify_reason: str | None = None,
        _allow_classify_cache_lookup: bool | None = None,
    ) -> dict[str, Any]:
        """Public non-streaming entry point.

        Wraps :meth:`_run_pipeline` and unpacks the terminal chunk.
        """
        final: dict[str, Any] | None = None
        async for chunk in self._run_pipeline(
            task,
            streaming=False,
            _pre_classified=_pre_classified,
            _classify_reason=_classify_reason,
            _allow_classify_cache_lookup=_allow_classify_cache_lookup,
        ):
            if chunk.get("done"):
                final = chunk
        if final is None or "payload" not in final:
            # Defensive: the non-streaming branch always yields a
            # terminal chunk with ``payload``. Reaching this means
            # something replaced the pipeline at runtime; fall back
            # to a direct impl call rather than returning ``None``.
            return await self._handle_task_impl(
                task,
                _pre_classified=_pre_classified,
                _classify_reason=_classify_reason,
                _allow_classify_cache_lookup=_allow_classify_cache_lookup,
            )
        return final["payload"]

    def handle_task_stream(self, task: IngressTask | BackgroundTask) -> AsyncGenerator[dict[str, Any], None]:  # type: ignore[override]  # FLOW_REDEF DP-1: ingress boundary accepts IngressTask | BackgroundTask
        """Public streaming entry point: the unified pipeline iterator."""
        return self._run_pipeline(task, streaming=True)

    async def _finalize_noise_turn(
        self,
        task: IngressTask,
        *,
        conversation_id: str,
        user_text: str,
        span_collector,
        classifications: list[tuple[str, str, float | None]],
        turns: list[dict[str, Any]],
        confidence: float | None,
        condensed_task: str,
        t0_request: float | None = None,
    ) -> dict[str, Any]:
        """Silent drop for noise turns: no dispatch, no speech, no turn
        record. Re-arms the pending clarifying question the prelude may
        have popped, then emits a trace so noise stays measurable."""
        latency_ms = (time.perf_counter() - t0_request) * 1000 if t0_request else 0.0
        async with _optional_span(span_collector, "dispatch", agent_id=NOISE_AGENT) as span:
            span["metadata"]["latency_ms"] = latency_ms
            await track_request(NOISE_AGENT, cache_hit=False, latency_ms=latency_ms)
        async with _optional_span(span_collector, "return", agent_id="orchestrator") as ret_span:
            ret_span["metadata"]["from_agent"] = NOISE_AGENT
            ret_span["metadata"]["agent_response"] = ""
            ret_span["metadata"]["final_response"] = ""
            ret_span["metadata"]["mediated"] = False
            ret_span["metadata"]["voice_followup"] = False
            ret_span["metadata"]["cache_stored_response"] = False
            ret_span["metadata"]["cache_stored_routing"] = False
            if not source_is_stateless_task(task.context.source if task.context else None):
                self._conversation_manager.restore_pending_question(conversation_id)
            if span_collector:
                await self._create_trace(
                    span_collector,
                    conversation_id,
                    user_text,
                    "",
                    NOISE_AGENT,
                    confidence,
                    condensed_task,
                    classifications,
                    turns,
                    task_context=task.context,
                    voice_followup=False,
                )
        return {
            "speech": "",
            "conversation_id": conversation_id,
            "routed_to": NOISE_AGENT,
            "action_executed": None,
            "voice_followup": False,
        }

    async def _handle_task_impl(
        self,
        task: IngressTask | BackgroundTask,
        *,
        _pre_classified: tuple[list[tuple[str, str, float | None]], bool] | None = None,
        _classify_reason: str | None = None,
        _allow_classify_cache_lookup: bool | None = None,
    ) -> dict[str, Any]:
        """Thin wrapper around the shared TaskPipeline phases."""
        t0_request = time.perf_counter()
        prelude = await self._run_pipeline_prelude(
            task,
            pre_classified=_pre_classified,
            classify_reason=_classify_reason,
            allow_classify_cache_lookup=_allow_classify_cache_lookup
            if _allow_classify_cache_lookup is not None
            else False,
            extended_metadata=True,
            publish_events=self._event_bus is not None,
        )
        if prelude.early_exit is not None:
            response = dict(prelude.early_exit)
            response.pop("_exit_type", None)
            response["conversation_id"] = prelude.conversation_id
            return response
        # DP-4: background turns early-exited in the prelude; only IngressTask reaches text reads.
        return await self._dispatch_and_finalize(cast(IngressTask, task), prelude, t0_request=t0_request)

    async def _dispatch_and_finalize(
        self,
        task: IngressTask,
        prelude: PipelinePreludeResult,
        *,
        t0_request: float | None = None,
    ) -> dict[str, Any]:
        """Non-streaming dispatch + finalization for a classified turn.

        Shared by :meth:`_handle_task_impl` and the streaming impl's
        multi-agent / sequential-send branches, which pass their own prelude
        result so the prelude (pending-question pop, turn fetch, language
        detection, memory search) runs exactly once per turn.
        """
        user_text = task.description

        conversation_id = prelude.conversation_id
        detected_language = prelude.detected_language
        span_collector = prelude.span_collector
        classifications = prelude.classifications
        target_agent = prelude.target_agent
        condensed_task = prelude.condensed_task
        confidence = prelude.confidence
        used_origin_context = prelude.used_origin_context

        # Phase 2: dispatch
        # P3: reuse the prelude's turn snapshot instead of a second fetch --
        # nothing stores a turn between the prelude and dispatch.
        turns = list(prelude.lang_turns)
        if len(classifications) == 1 and target_agent == NOISE_AGENT:
            return await self._finalize_noise_turn(
                task,
                conversation_id=conversation_id,
                user_text=user_text,
                span_collector=span_collector,
                classifications=classifications,
                turns=turns,
                confidence=confidence,
                condensed_task=condensed_task,
                t0_request=t0_request,
            )
        if self._event_bus is not None:
            await self._event_bus.publish(
                "pipeline.pre_dispatch",
                {"task": task, "classifications": classifications, "target_agent": target_agent},
            )
        dispatch_result = await self._pipeline_director.run_dispatch(
            task,
            classifications,
            user_text,
            conversation_id,
            turns,
            span_collector,
            detected_language,
            task.context,
        )
        if self._event_bus is not None:
            await self._event_bus.publish(
                "pipeline.post_dispatch",
                {"task": task, "dispatch_result": dispatch_result},
            )

        if dispatch_result.directive:
            # M-12: directive turns are real turns -- persist the turn and
            # trace before returning (no cache store).
            resolved_entities = await extract_resolved_entities(
                dispatch_result.action_executed, getattr(self, "_entity_index", None)
            )
            await self._store_turn(
                conversation_id,
                user_text,
                dispatch_result.speech,
                agent_id=dispatch_result.routed_to,
                resolved_entities=resolved_entities,
                user_id=task.context.user_id if task.context else None,
                language=detected_language,
                source=task.context.source if task.context else None,
                memory_user_id=personalization_user_id(task.context)[0],
                speaker_profile_id=speaker_profile_id(task.context),
            )
            if span_collector:
                await self._create_trace(
                    span_collector,
                    conversation_id,
                    user_text,
                    dispatch_result.speech,
                    dispatch_result.target_agent,
                    confidence,
                    condensed_task,
                    classifications,
                    turns,
                    task_context=task.context,
                    voice_followup=False,
                )
            return {
                "speech": dispatch_result.speech,
                "conversation_id": conversation_id,
                "routed_to": dispatch_result.routed_to,
                "action_executed": None,
                "voice_followup": False,
                "directive": dispatch_result.directive,
                "reason": dispatch_result.directive_reason,
            }

        # Phase 3: finalization
        response = await self._pipeline_director.run_finalization(
            task,
            dispatch_result,
            user_text,
            detected_language,
            conversation_id,
            turns,
            span_collector,
            classifications,
            dispatch_result.agent_voice_followup,
            used_origin_context,
            confidence=confidence,
            condensed_task=condensed_task,
            routing_entry_id=prelude.routing_entry_id,
        )
        response["conversation_id"] = conversation_id
        return response

    async def _handle_task_stream_impl(
        self, task: IngressTask | BackgroundTask
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Streaming turn with a guaranteed filler-task cleanup.

        The per-turn :class:`_FillerSlot` owns the filler-generation task
        (speculative or dispatch-time). Whatever exit the turn takes --
        early exit, routing without a filler, error, or client cancellation
        (``aclose`` / ``CancelledError``) -- the ``finally`` cancels and
        awaits whatever task is left, so it never outlives the turn and its
        outcome is always retrieved.
        """
        filler_slot = _FillerSlot(t0=time.perf_counter())
        try:
            async with contextlib.aclosing(self._stream_turn(task, filler_slot)) as turn:
                async for chunk in turn:
                    yield chunk
        finally:
            await _cancel_filler_future(filler_slot.task)

    def _claim_filler_generation(
        self, filler_slot: _FillerSlot, user_text: str, target_agent: str, language: str
    ) -> FillerGeneration:
        """Hand the routed filler path its generation task.

        Reuses the speculative task when the prelude started one; otherwise
        (``filler.speculative_start`` off) starts generation now, at dispatch
        time, with the routed target agent.
        """
        if filler_slot.generation is None:
            filler_slot.generation = FillerGeneration(
                lambda: self._invoke_filler_agent(user_text, target_agent, language),
                t0=filler_slot.t0,
                speculative=False,
            )
        return filler_slot.generation

    async def _discard_filler_generation(
        self,
        filler_slot: _FillerSlot,
        span_collector: Any,
        t0_request_utc: datetime,
        *,
        reason: str,
        target_agent: str | None = None,
        sequential_send: bool = False,
    ) -> None:
        """Cancel a speculative filler the routed turn does not use.

        Records a ``filler_generate`` span (``was_sent=false``, ``cancelled``
        = the generation was still running, ``cancel_reason`` = why it was
        discarded) so the wasted generation stays visible in the trace. No-op
        when no generation was started.
        """
        generation = filler_slot.generation
        if generation is None:
            return
        filler_slot.generation = None
        task = generation.task
        # True when the generation was still running and had to be cut off;
        # a finished-but-unused filler is discarded, not cancelled.
        cancelled = not task.done()
        filler_text = ""
        if task.done() and not task.cancelled() and task.exception() is None:
            filler_text = task.result() or ""
        await _cancel_filler_future(task)
        logger.debug("Speculative filler discarded (%s) for %s", reason, target_agent)
        async with _optional_span(span_collector, "filler_generate", agent_id="filler-agent") as fg_span:
            fg_span["metadata"]["target_agent"] = target_agent
            fg_span["metadata"]["filler_text"] = filler_text
            fg_span["metadata"]["was_sent"] = False
            fg_span["metadata"]["cancelled"] = cancelled
            fg_span["metadata"]["cancel_reason"] = reason
            if sequential_send:
                fg_span["metadata"]["sequential_send"] = True
            _apply_filler_rejection(fg_span, generation)
            _apply_filler_generate_timing(fg_span, generation, t0_request_utc)

    async def _stream_turn(
        self, task: IngressTask | BackgroundTask, filler_slot: _FillerSlot
    ) -> AsyncGenerator[dict[str, Any], None]:
        span_collector = task.span_collector
        t0_request = filler_slot.t0
        t0_request_utc = datetime.now(UTC)

        prelude = await self._run_pipeline_prelude(
            task,
            extended_metadata=False,
            publish_events=False,
            filler_slot=filler_slot,
        )
        if prelude.early_exit is not None:
            ee = prelude.early_exit
            exit_type = ee.get("_exit_type", "")
            await self._discard_filler_generation(
                filler_slot, prelude.span_collector, t0_request_utc, reason=exit_type or "early_exit"
            )
            if exit_type == "classification_error":
                yield {
                    "token": "",
                    "done": True,
                    "conversation_id": prelude.conversation_id,
                    "mediated_speech": strip_markdown(ee.get("speech", "")),
                    "error": _stringify_error(ee["error"]),
                }
            elif exit_type == "background_turn":
                final_chunk: dict[str, Any] = {
                    "token": "",
                    "done": True,
                    "conversation_id": prelude.conversation_id,
                    "mediated_speech": strip_markdown(ee.get("speech", "")),
                    "routed_to": ee.get("routed_to", "orchestrator"),
                    "sanitized": True,
                }
                if ee.get("action_executed"):
                    final_chunk["action_executed"] = ee["action_executed"]
                if ee.get("error"):
                    final_chunk["error"] = _stringify_error(ee["error"])
                yield final_chunk
            else:
                # cache_replay / approval / enrollment exit: forward
                # routing/action metadata so the streaming done frame carries
                # the same bridge fields as the single-agent path (M-7). An
                # enrollment exit has no action and never a voice follow-up.
                final_chunk = {
                    "token": ee["speech"],
                    "done": True,
                    "conversation_id": prelude.conversation_id,
                    "mediated_speech": ee["speech"],
                    "routed_to": ee.get("routed_to", "orchestrator"),
                    "sanitized": True,
                }
                if ee.get("action_executed"):
                    final_chunk["action_executed"] = ee["action_executed"]
                if ee.get("voice_followup"):
                    final_chunk["voice_followup"] = True
                yield final_chunk
            return

        # DP-4: background turns early-exited in the prelude; only IngressTask reaches text reads.
        task = cast(IngressTask, task)
        user_text = task.description
        conversation_id = prelude.conversation_id
        detected_language = prelude.detected_language
        lang_turns = prelude.lang_turns
        span_collector = prelude.span_collector
        classifications = prelude.classifications
        target_agent = prelude.target_agent
        condensed_task = prelude.condensed_task
        confidence = prelude.confidence
        used_origin_context = prelude.used_origin_context

        if len(classifications) == 1 and target_agent == CANCEL_INTERACTION_AGENT:
            await self._discard_filler_generation(
                filler_slot, span_collector, t0_request_utc, reason="cancel_interaction", target_agent=target_agent
            )
            async with _optional_span(span_collector, "dispatch", agent_id=CANCEL_INTERACTION_AGENT) as span:
                full_speech = await generate_cancel_speech(detected_language, user_text)
                latency_ms = (time.perf_counter() - t0_request) * 1000
                span["metadata"]["latency_ms"] = latency_ms
                await track_request(CANCEL_INTERACTION_AGENT, cache_hit=False, latency_ms=latency_ms)
            async with _optional_span(span_collector, "return", agent_id="orchestrator") as ret_span:
                ret_span["metadata"]["from_agent"] = target_agent
                ret_span["metadata"]["agent_response"] = full_speech
                vf_eff = False
                ret_span["metadata"]["final_response"] = full_speech
                ret_span["metadata"]["mediated"] = False
                ret_span["metadata"]["voice_followup"] = vf_eff
                ret_span["metadata"]["cache_stored_response"] = False
                ret_span["metadata"]["cache_stored_routing"] = False
                await self._store_turn(
                    conversation_id,
                    user_text,
                    full_speech,
                    agent_id=target_agent,
                    user_id=task.context.user_id if task.context else None,
                    language=detected_language,
                    source=task.context.source if task.context else None,
                    memory_user_id=personalization_user_id(task.context)[0],
                    speaker_profile_id=speaker_profile_id(task.context),
                )
                if span_collector:
                    clf = classifications
                    await self._create_trace(
                        span_collector,
                        conversation_id,
                        user_text,
                        full_speech,
                        target_agent,
                        confidence,
                        condensed_task,
                        clf,
                        lang_turns,
                        task_context=task.context,
                        voice_followup=vf_eff,
                    )
            mediated_text = strip_markdown(full_speech)
            final_chunk = {
                "token": "",
                "done": True,
                "conversation_id": conversation_id,
                "mediated_speech": mediated_text,
                "routed_to": target_agent,
                "sanitized": True,
            }
            if vf_eff:
                final_chunk["voice_followup"] = True
            yield final_chunk
            return

        if len(classifications) == 1 and target_agent == NOISE_AGENT:
            await self._discard_filler_generation(
                filler_slot, span_collector, t0_request_utc, reason="noise", target_agent=target_agent
            )
            await self._finalize_noise_turn(
                task,
                conversation_id=conversation_id,
                user_text=user_text,
                span_collector=span_collector,
                classifications=classifications,
                turns=lang_turns,
                confidence=confidence,
                condensed_task=condensed_task,
                t0_request=t0_request,
            )
            yield {
                "token": "",
                "done": True,
                "conversation_id": conversation_id,
                "mediated_speech": "",
                "routed_to": NOISE_AGENT,
                "sanitized": True,
            }
            return

        # Multi-agent: yield progress marker, then fall back to non-streaming handle_task
        is_sequential_send = any(a == "send-agent" for a, _, _ in classifications) and any(
            a != "send-agent" for a, _, _ in classifications
        )

        # Sequential send: fall back to non-streaming, with filler support
        if is_sequential_send:
            yield {
                "token": "",
                "done": False,
                "conversation_id": conversation_id,
                "status": "sequential_send",
            }

            # Determine which content agent to check for filler
            content_agent_ids = [a for a, _, _ in classifications if a != "send-agent"]
            content_agent_for_filler = content_agent_ids[0] if content_agent_ids else None
            seq_use_filler = (
                content_agent_for_filler is not None
                and source_allows_filler(task.context.source if task.context else None)
                and await self._should_send_filler(content_agent_for_filler)
            )
            language = detected_language

            seq_filler_sent = False
            seq_filler_text = ""
            seq_filler_generated = False
            seq_filler_send_ms = 0.0
            seq_filler_threshold_ms = 1000
            seq_generation: FillerGeneration | None = None

            if seq_use_filler:
                seq_filler_threshold_ms = await self._get_filler_threshold_ms()
                # Race the dispatch against the filler threshold. The prelude
                # already ran: dispatch + finalize directly (no second prelude).
                task_coro = self._dispatch_and_finalize(task, prelude, t0_request=t0_request)
                task_future = asyncio.create_task(task_coro)
                # Reuse the speculative filler generation (started before
                # classification) or, with speculative start off, kick it off
                # now so a slow agent hears the filler at ~threshold instead
                # of threshold + filler-LLM latency. Cancelled when the agent
                # answers before the threshold fires.
                seq_generation = self._claim_filler_generation(
                    filler_slot, user_text, content_agent_for_filler or "", language
                )
                filler_future = seq_generation.task
                try:
                    elapsed = time.perf_counter() - t0_request
                    remaining = max(0, seq_filler_threshold_ms / 1000 - elapsed)

                    done_set, _ = await asyncio.wait({task_future}, timeout=remaining)
                    if done_set:
                        # handle_task completed before threshold -- no filler
                        # needed. A filler that already finished is still traced.
                        result = task_future.result()
                        if (
                            filler_future.done()
                            and not filler_future.cancelled()
                            and filler_future.exception() is None
                            and filler_future.result()
                        ):
                            seq_filler_generated = True
                            seq_filler_text = filler_future.result() or ""
                        await _cancel_filler_future(filler_future)
                    else:
                        # Threshold exceeded -- filler generation is already
                        # running (or done). Race it against the dispatch: an
                        # answer that lands first makes the filler obsolete. A
                        # finished filler wins the wait immediately.
                        await asyncio.wait({filler_future, task_future}, return_when=asyncio.FIRST_COMPLETED)
                        filler_text = None
                        if filler_future.done():
                            if not filler_future.cancelled() and filler_future.exception() is None:
                                filler_text = filler_future.result()
                        else:
                            await _cancel_filler_future(filler_future)

                        if filler_text and not task_future.done():
                            seq_filler_generated = True
                            seq_filler_text = filler_text
                            seq_filler_send_ms = (time.perf_counter() - t0_request) * 1000
                            yield {
                                "filler_push": filler_text,
                                "done": False,
                                "conversation_id": conversation_id,
                            }
                            seq_filler_sent = True
                        elif filler_text:
                            seq_filler_generated = True
                            seq_filler_text = filler_text

                        result = await task_future
                except BaseException:
                    # Never abandon the detached futures: cancel them and
                    # await them so their exceptions are retrieved before the
                    # original failure/cancellation propagates.
                    await _cancel_filler_future(filler_future)
                    if not task_future.done():
                        task_future.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task_future
                    elif not task_future.cancelled():
                        task_future.exception()
                    raise
            else:
                await self._discard_filler_generation(
                    filler_slot,
                    span_collector,
                    t0_request_utc,
                    reason="target_not_eligible",
                    target_agent=content_agent_for_filler,
                    sequential_send=True,
                )
                result = await self._dispatch_and_finalize(task, prelude, t0_request=t0_request)

            # Record filler_generate span: real generation window (task start
            # to completion), not the threshold race.
            if seq_generation is not None and (seq_filler_generated or seq_generation.rejected_reason):
                async with _optional_span(span_collector, "filler_generate", agent_id="filler-agent") as fg_span:
                    fg_span["metadata"]["threshold_ms"] = seq_filler_threshold_ms
                    fg_span["metadata"]["target_agent"] = content_agent_for_filler
                    fg_span["metadata"]["filler_text"] = seq_filler_text
                    fg_span["metadata"]["sequential_send"] = True
                    fg_span["metadata"]["was_sent"] = seq_filler_sent
                    if not seq_filler_sent:
                        # Finished but unused: the dispatch answered first.
                        fg_span["metadata"]["cancelled"] = False
                        fg_span["metadata"]["cancel_reason"] = "agent_first"
                    _apply_filler_rejection(fg_span, seq_generation)
                    _apply_filler_generate_timing(fg_span, seq_generation, t0_request_utc)

            # Record filler_send span
            if seq_filler_sent:
                async with _optional_span(span_collector, "filler_send", agent_id="filler-agent") as fs_span:
                    fs_span["metadata"]["target_agent"] = content_agent_for_filler
                    fs_span["metadata"]["filler_text"] = seq_filler_text
                    fs_span["metadata"]["sequential_send"] = True
                    if seq_filler_send_ms > 0:
                        actual_start = t0_request_utc + timedelta(milliseconds=seq_filler_send_ms)
                        fs_span["start_time"] = actual_start.isoformat()
                        fs_span["_override_duration_ms"] = 0

            seq_final = {
                "token": result["speech"],
                "done": True,
                "conversation_id": conversation_id,
                "mediated_speech": result["speech"],
            }
            # M-8: sequential-send terminal chunks carry the bridge metadata.
            if result.get("routed_to"):
                seq_final["routed_to"] = result["routed_to"]
            if result.get("action_executed"):
                seq_final["action_executed"] = result["action_executed"]
            if result.get("voice_followup"):
                seq_final["voice_followup"] = True
            yield seq_final
            return

        if len(classifications) > 1:
            # Multi-agent turns get no filler.
            await self._discard_filler_generation(filler_slot, span_collector, t0_request_utc, reason="multi_agent")
            yield {
                "token": "",
                "done": False,
                "conversation_id": conversation_id,
                "status": "multi_agent",
                "agents": [a for a, _, _ in classifications],
            }
            result = await self._dispatch_and_finalize(task, prelude, t0_request=t0_request)
            multi_final = {
                "token": result["speech"],
                "done": True,
                "conversation_id": conversation_id,
                "mediated_speech": result["speech"],
            }
            # M-8: multi-agent terminal chunks carry the bridge metadata.
            if result.get("routed_to"):
                multi_final["routed_to"] = result["routed_to"]
            if result.get("action_executed"):
                multi_final["action_executed"] = result["action_executed"]
            if result.get("voice_followup"):
                multi_final["voice_followup"] = True
            yield multi_final
            return

        # 2. Build context and task (single agent streaming)
        # P3: reuse the prelude's turn snapshot instead of a second fetch.
        turns = list(lang_turns)
        language = detected_language
        context = TaskContext(conversation_turns=turns, language=language)
        if task.context:
            context.device_id = task.context.device_id
            context.area_id = task.context.area_id
            context.device_name = task.context.device_name
            context.area_name = task.context.area_name
            context.user_id = task.context.user_id
            context.source = task.context.source
            context.injection_detected = task.context.injection_detected
            # Session memory: matches resolved by the prelude overlap task.
            context.memory_context = task.context.memory_context
            # Follow-up signal: pending-question state attached by the prelude.
            context.pending_question = task.context.pending_question
            context.is_followup = task.context.is_followup
            context.topic_continuation = task.context.topic_continuation
            # Speaker identification: prompt context only, never auth.
            context.speaker = task.context.speaker
            # Requesting person (HA user -> person.*): wording only.
            context.requester_person = task.context.requester_person
            context.requester_name = task.context.requester_name
            # Phase 6: anaphora recency hints populated in the prelude.
            context.last_entities = list(task.context.last_entities)
            # AI task: vision pre-step image description (untrusted context).
            context.attachment_description = task.context.attachment_description
        if self._ha_client:
            await populate_task_context_home_context(context, self._ha_client)

        # First-frame latency: resolve the personality up front (TTL-cached,
        # cheap) and probe the mediation inputs (calendar reminder + organic
        # followup roll) concurrently with the dispatch. The probe result
        # decides -- when the first agent chunk arrives -- whether agent
        # tokens relay straight through (mediation inactive: no personality
        # and no reminder) or stay buffered for the mediation LLM.
        personality = await self._get_personality_cached()
        mediation_inputs_task = asyncio.create_task(
            self._prepare_mediation_inputs(task, has_error=False, language=language)
        )

        agent_task = DispatchTask(
            description=condensed_task,
            conversation_id=conversation_id,
            context=context,
        )

        # 3. Dispatch via A2A message/stream
        request = build_stream_request(
            target_agent,
            agent_task,
            request_id=conversation_id or "orchestrator-stream",
            span_collector=span_collector,
        )

        t0_dispatch = time.perf_counter()
        sc = StreamingContext()
        # Text-only sources (FILLER_EXEMPT_SOURCES) never get a filler: no
        # filler LLM call and no threshold race before the first token.
        use_filler = source_allows_filler(context.source) and await self._should_send_filler(target_agent)
        filler_threshold_ms = await self._get_filler_threshold_ms() if use_filler else 1000
        # P3-10: per-request filler-decision log; debug.
        logger.debug("Filler decision for %s: use_filler=%s", target_agent, use_filler)

        # Reuse the speculative filler generation (started before
        # classification) or, with speculative start off, start it now at
        # dispatch time so a slow agent hears the filler at ~threshold
        # instead of threshold + filler-LLM latency. Cancelled as soon as the
        # agent answers before the threshold (or when the turn ends without
        # the filler being sent); a target that gets no filler discards the
        # speculative task right away.
        filler_generation: FillerGeneration | None = None
        if use_filler:
            filler_generation = self._claim_filler_generation(filler_slot, user_text, target_agent, language)
        else:
            await self._discard_filler_generation(
                filler_slot, span_collector, t0_request_utc, reason="target_not_eligible", target_agent=target_agent
            )
        filler_task = filler_generation.task if filler_generation is not None else None

        # Relay state for the first-frame-latency path: when mediation is
        # inactive for the turn (no personality configured, no reminder
        # pending), agent tokens are yielded straight to the client instead
        # of being buffered until the terminal frame.
        relay_state: dict[str, Any] = {
            "decided": False,
            "enabled": False,
            "reminder_text": None,
            "allow_organic_followup": False,
        }

        async def _ensure_relay_decided() -> None:
            """Await the pre-dispatch mediation probe once and latch the relay decision."""
            if relay_state["decided"]:
                return
            relay_state["decided"] = True
            try:
                reminder_text, allow_organic_followup = await mediation_inputs_task
            except asyncio.CancelledError:
                raise
            except Exception:
                # Mediation must never break the turn: degrade to no-reminder
                # (tokens relay, the reminder is dropped for this turn).
                logger.debug("Mediation inputs probe failed; assuming no reminder", exc_info=True)
                reminder_text, allow_organic_followup = None, False
            relay_state["reminder_text"] = reminder_text
            relay_state["allow_organic_followup"] = allow_organic_followup
            # Mediation runs whenever a personality is configured OR a
            # reminder must be woven in. Only a mediation-inactive turn
            # (neither applies) relays agent tokens straight through.
            relay_state["enabled"] = not (reminder_text or personality.strip())

        def _discard_mediation_inputs() -> None:
            """Release the mediation probe on early exits (timeout/directive)."""
            if not mediation_inputs_task.done():
                mediation_inputs_task.cancel()
                return
            if not mediation_inputs_task.cancelled():
                # Retrieve the outcome so a probe failure never logs
                # "exception was never retrieved" on paths that ignore it.
                mediation_inputs_task.exception()

        async def _process_chunk(chunk):
            """Process a single stream chunk: collect speech, detect actions,
            and return a relay chunk when tokens stream straight through."""
            chunk_result = chunk if isinstance(chunk, dict) else {}
            token = chunk_result.get("token", "")
            done = chunk_result.get("done", False)
            error = chunk_result.get("error")
            if error:
                logger.warning("Agent streaming error: %s", error)
                sc.stream_error = _stringify_error(error)
            if token:
                sc.append_speech(token)
            if done and chunk_result.get("action_executed"):
                sc.action_executed = chunk_result["action_executed"]
            if done and chunk_result.get("voice_followup"):
                sc.stream_voice_followup = True
            if done and chunk_result.get("directive"):
                sc.stream_directive = chunk_result["directive"]
                sc.stream_reason = chunk_result.get("reason")
            if done:
                sc.speech_source = speech_source_of(chunk_result.get("metadata"))
                sc.followup_choices = choices_from_metadata(chunk_result.get("metadata"))
                sc.verify_unconfirmed = verify_unconfirmed_of(chunk_result.get("metadata"))
                sc.visual_response = visual_from_result(chunk_result)
            await _ensure_relay_decided()
            if not relay_state["enabled"] or not token:
                return None
            # Directive turns speak through their own terminal frame, and
            # errored turns fall back to the buffered terminal speech.
            if sc.stream_directive or sc.stream_error:
                return None
            if done and not sc.relayed_tokens and needs_template_localization(sc.speech_source, language):
                # English executor template in a non-English turn: hold the
                # one-shot answer back; finalization localizes it and sends
                # it as the terminal frame's mediated_speech.
                sc.speech_held_for_localization = True
                return None
            sc.relayed_tokens = True
            return {"token": token, "done": False, "conversation_id": conversation_id}

        # M-11: the streaming dispatch shares the per-agent timeout budget of
        # the non-streaming path (same registry resolution as
        # ``DispatchManager.resolve_dispatch_timeout``). The budget is one
        # absolute deadline, enforced on the queue reads inside the relay
        # generator and never across a ``yield``: an ``asyncio.timeout``
        # around the consuming ``async for`` would fire its cancellation
        # inside the consumer's code while the generator is suspended.
        stream_dispatch_timeout = await self._dispatch_manager.resolve_dispatch_timeout(target_agent)
        loop = asyncio.get_running_loop()
        stream_deadline = loop.time() + stream_dispatch_timeout
        # Double-execution guard: flipped by the executor once the agent's HA
        # service call starts (see app.ha_client.action_marker).
        ha_marker = HaActionMarker()

        def _remaining_budget() -> float:
            return max(0.0, stream_deadline - loop.time())

        def _filler_result(filler: asyncio.Task | None) -> str | None:
            if filler is None or not filler.done() or filler.cancelled():
                return None
            exc = filler.exception()
            if exc is not None:
                logger.debug("Filler generation failed", exc_info=exc)
                return None
            return filler.result()

        async def _stream_agent(stream_iter):
            """Relay agent chunks through a reader task, racing the filler.

            A reader task fills a queue; this generator consumes it. Every
            queue read is bounded by the dispatch deadline and raises
            :class:`_StreamDispatchTimeoutError` once it is spent. With a filler,
            the first chunk races the filler threshold; past the threshold
            the filler generation races the first chunk (an agent answer
            that lands first makes the filler obsolete).
            """
            queue: asyncio.Queue = asyncio.Queue()
            sentinel = object()

            async def _reader():
                try:
                    with track_ha_actions(ha_marker):
                        async for chunk in stream_iter:
                            queue.put_nowait(chunk)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # A failing stream becomes an error frame, so the
                    # fallback handling sees it instead of a silent end.
                    logger.warning("Agent %s stream raised", target_agent, exc_info=True)
                    queue.put_nowait({"token": "", "done": True, "error": f"{target_agent}: stream failed"})
                finally:
                    queue.put_nowait(sentinel)

            async def _await_get(get_task: asyncio.Task) -> Any:
                done, _ = await asyncio.wait({get_task}, timeout=_remaining_budget())
                if get_task not in done:
                    raise _StreamDispatchTimeoutError
                return get_task.result()

            async def _next_item() -> Any:
                get_task = asyncio.ensure_future(queue.get())
                try:
                    return await _await_get(get_task)
                finally:
                    if not get_task.done():
                        get_task.cancel()

            reader_task = asyncio.create_task(_reader())
            try:
                if use_filler:
                    elapsed_since_request = time.perf_counter() - t0_request
                    remaining_threshold = max(0.0, filler_threshold_ms / 1000 - elapsed_since_request)
                    # P3-10: per-request filler timing detail; debug.
                    logger.debug(
                        "Filler remaining threshold: %.1fms (elapsed %.0fms)",
                        remaining_threshold * 1000,
                        elapsed_since_request * 1000,
                    )
                    get_task = asyncio.ensure_future(queue.get())
                    try:
                        done, _ = await asyncio.wait({get_task}, timeout=min(remaining_threshold, _remaining_budget()))
                        if get_task in done:
                            # Agent answered (or its stream ended) before the
                            # threshold -- the filler is no longer needed. A
                            # filler that already finished is still traced.
                            logger.debug("First chunk arrived before threshold")
                            filler_text = _filler_result(filler_task)
                            if filler_text:
                                sc.filler_generated = True
                                sc.filler_text_sent = filler_text
                                sc.filler_skip_reason = "agent_first"
                            item = get_task.result()
                        elif _remaining_budget() <= 0:
                            raise _StreamDispatchTimeoutError
                        else:
                            # Agent is slow: race the (usually finished)
                            # filler generation against the first chunk. A
                            # finished filler wins the wait immediately.
                            logger.debug("Threshold exceeded, racing filler for %s", target_agent)
                            race: set[asyncio.Future] = {get_task}
                            if filler_task is not None:
                                race.add(filler_task)
                            done, _ = await asyncio.wait(
                                race, timeout=_remaining_budget(), return_when=asyncio.FIRST_COMPLETED
                            )
                            if not done:
                                raise _StreamDispatchTimeoutError
                            filler_text = _filler_result(filler_task)
                            logger.debug(
                                "Filler generation result: %s", repr(filler_text[:80]) if filler_text else "None"
                            )
                            if filler_text:
                                sc.filler_generated = True
                                sc.filler_text_sent = filler_text
                            if get_task.done():
                                # FLOW-MED-3: the agent answered first (or in
                                # the same tick) -- skip the filler.
                                logger.debug("Agent responded during filler generation, skipping filler")
                                if filler_text:
                                    sc.filler_skip_reason = "agent_first"
                                item = get_task.result()
                            else:
                                if filler_text:
                                    sc.filler_send_ms = (time.perf_counter() - t0_request) * 1000
                                    yield {
                                        "filler_push": filler_text,
                                        "done": False,
                                        "conversation_id": conversation_id,
                                    }
                                    sc.filler_sent = True
                                    logger.debug("Filler sent for %s: %s", target_agent, filler_text[:80])
                                item = await _await_get(get_task)
                        # When the agent wins either race, relay its answer while the
                        # filler unwinds. The outer finally still drains the task.
                        if filler_task is not None and not filler_task.done() and not filler_task.cancelling():
                            filler_task.cancel()
                    finally:
                        if not get_task.done():
                            get_task.cancel()
                else:
                    item = await _next_item()

                # A stream that ended without any chunk returns right away
                # (the sentinel is the first item).
                while item is not sentinel:
                    relay_chunk = await _process_chunk(item)
                    if relay_chunk is not None:
                        yield relay_chunk
                    item = await _next_item()
            finally:
                # The turn ended (agent answered, stream failed, or the
                # dispatch timed out) -- make sure the filler task and
                # the reader do not outlive the turn.
                try:
                    await _cancel_filler_future(filler_task)
                finally:
                    # Even a caller cancellation during the drain must close the reader.
                    reader_task.cancel()
                    try:
                        await asyncio.wait_for(reader_task, timeout=5.0)
                    except (asyncio.CancelledError, TimeoutError):
                        pass
                    except Exception:
                        logger.debug("reader_task cleanup raised", exc_info=True)
                    try:
                        await stream_iter.aclose()
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.debug("stream_iter.aclose() raised during cleanup", exc_info=True)

        stream_timed_out = False
        async with _optional_span(span_collector, "dispatch", agent_id=target_agent) as span:
            span["metadata"]["dispatch_timeout_sec"] = stream_dispatch_timeout
            _t_stream_start = time.perf_counter()
            try:
                async for token_dict in _stream_agent(self._dispatcher.dispatch_stream(request)):
                    yield token_dict
            except _StreamDispatchTimeoutError:
                logger.warning(
                    "Streaming dispatch to %s timed out after %.1fs",
                    target_agent,
                    stream_dispatch_timeout,
                )
                span["metadata"]["stream_timeout"] = True
                stream_timed_out = True
            _t_stream_end = time.perf_counter()
            logger.info(
                "dispatch_stream agent=%s stream_inner=%.1fms",
                target_agent,
                (_t_stream_end - _t_stream_start) * 1000,
            )
            span["metadata"]["token_count"] = len(sc.collected_speech)
            span["metadata"]["agent_response"] = "".join(sc.collected_speech)
            if sc.filler_sent:
                span["metadata"]["filler_sent"] = True
            if sc.relayed_tokens:
                span["metadata"]["agent_tokens_relayed"] = True
            if sc.speech_held_for_localization:
                span["metadata"]["speech_held_for_localization"] = True
        # Kept to record the mediation outcome below; spans are sanitized
        # and flushed only after the turn's stream has finished.
        dispatch_span = span

        latency_ms = (time.perf_counter() - t0_dispatch) * 1000
        track_request_background(target_agent, cache_hit=False, latency_ms=latency_ms)

        # Record filler_generate span (always, if filler was generated -- even
        # if not sent): real generation window (task start to completion), not
        # the threshold race.
        if filler_generation is not None and (sc.filler_generated or filler_generation.rejected_reason):
            async with _optional_span(span_collector, "filler_generate", agent_id="filler-agent") as fg_span:
                fg_span["metadata"]["threshold_ms"] = filler_threshold_ms
                fg_span["metadata"]["target_agent"] = target_agent
                fg_span["metadata"]["filler_text"] = sc.filler_text_sent
                fg_span["metadata"]["was_sent"] = sc.filler_sent
                if not sc.filler_sent:
                    # Finished but unused: the agent's first chunk won.
                    fg_span["metadata"]["cancelled"] = False
                    fg_span["metadata"]["cancel_reason"] = sc.filler_skip_reason or "agent_first"
                _apply_filler_rejection(fg_span, filler_generation)
                _apply_filler_generate_timing(fg_span, filler_generation, t0_request_utc)

        # Record filler_send span (only if filler was actually yielded to user)
        if sc.filler_sent:
            async with _optional_span(span_collector, "filler_send", agent_id="filler-agent") as fs_span:
                fs_span["metadata"]["target_agent"] = target_agent
                fs_span["metadata"]["filler_text"] = sc.filler_text_sent
                if sc.filler_send_ms > 0:
                    actual_start = t0_request_utc + timedelta(milliseconds=sc.filler_send_ms)
                    fs_span["start_time"] = actual_start.isoformat()
                    fs_span["_override_duration_ms"] = 0

        if sc.stream_directive:
            # M-12: directive turns are real turns -- persist the turn and
            # trace before yielding the terminal chunk (no cache store).
            directive_speech = "".join(sc.collected_speech)
            resolved_entities = await extract_resolved_entities(
                sc.action_executed, getattr(self, "_entity_index", None)
            )
            await self._store_turn(
                conversation_id,
                user_text,
                directive_speech,
                agent_id=target_agent,
                resolved_entities=resolved_entities,
                user_id=task.context.user_id if task.context else None,
                language=language,
                source=task.context.source if task.context else None,
                memory_user_id=personalization_user_id(task.context)[0],
                speaker_profile_id=speaker_profile_id(task.context),
            )
            if span_collector:
                await self._create_trace(
                    span_collector,
                    conversation_id,
                    user_text,
                    directive_speech,
                    target_agent,
                    confidence,
                    condensed_task,
                    classifications,
                    turns,
                    task_context=task.context,
                    voice_followup=False,
                )
            final_chunk = {
                "token": "",
                "done": True,
                "conversation_id": conversation_id,
                "directive": sc.stream_directive,
                "routed_to": target_agent,
            }
            if sc.stream_reason is not None:
                final_chunk["reason"] = sc.stream_reason
            _discard_mediation_inputs()
            yield final_chunk
            return

        # 4. Store conversation turn and create trace summary
        # P0: relayed agent tokens are raw LLM stream output (pre-P0 the
        # agent speech arrived pre-stripped from complete()); strip the
        # assembled speech so stored turns / cache entries stay clean.
        full_speech = "".join(sc.collected_speech).strip()
        routed_to = target_agent
        # Set when the turn speaks an orchestrator-generated (canned) line.
        canned_code: str | None = None
        # True when the speech comes from the recovery path below (fallback
        # agent or canned line), not from the streamed agent.
        recovered = False
        if stream_timed_out:
            sc.stream_error = f"Streaming dispatch to {target_agent} timed out after {stream_dispatch_timeout:.1f}s."
            if not sc.relayed_tokens:
                recovered = True
                full_speech, routed_to, recovered_action, canned_code = await self._recover_failed_stream(
                    agent_task,
                    target_agent,
                    conversation_id=conversation_id,
                    span_collector=span_collector,
                    reason="stream_timeout",
                    ha_action_started=ha_marker.started,
                    canned_speech=_CANNED_TIMEOUT_SPEECH,
                    canned_code=CANNED_CODE_TIMEOUT,
                )
                if recovered_action:
                    sc.action_executed = recovered_action
            # Tokens already relayed: the partial answer was spoken and
            # cannot be retracted -- nothing is appended after it.
        elif sc.stream_error is not None and not full_speech:
            # The agent failed before producing text (the transport turns
            # handler exceptions into an error done-frame): mirror the
            # non-streaming fallback instead of speaking a canned line.
            recovered = True
            full_speech, routed_to, recovered_action, canned_code = await self._recover_failed_stream(
                agent_task,
                target_agent,
                conversation_id=conversation_id,
                span_collector=span_collector,
                reason="agent_error",
                ha_action_started=ha_marker.started,
                canned_speech=_CANNED_GENERAL_ERROR_SPEECH,
                canned_code=CANNED_CODE_AGENT_ERROR,
            )
            if recovered_action:
                sc.action_executed = recovered_action
            if canned_code is None or target_agent == FALLBACK_AGENT:
                # The fallback agent answered (or the target IS the fallback
                # agent): one user-facing response, no transport error.
                sc.stream_error = None
        elif sc.stream_error is not None and target_agent == FALLBACK_AGENT:
            # For the fallback general-agent path, return a single user-facing
            # response instead of surfacing a transport-level stream error.
            sc.stream_error = None
        has_error = sc.stream_error is not None or canned_code is not None

        # Check if mediation streaming is enabled (default on since the
        # first-frame-latency rework; set to "false" to opt out).
        mediation_streaming_enabled_raw = await SettingsRepository.get_value(
            "orchestrator.mediation_streaming_enabled", "true"
        )
        mediation_streaming_enabled = (mediation_streaming_enabled_raw or "true").lower() == "true"

        # Consume the pre-dispatch mediation probe (started before dispatch,
        # so it is long finished by now). Mirror
        # _prepare_mediation_inputs(has_error=True): no reminder injection
        # and no organic followup on failed turns.
        await _ensure_relay_decided()
        reminder_text = relay_state["reminder_text"]
        allow_organic_followup = relay_state["allow_organic_followup"]
        if has_error:
            reminder_text, allow_organic_followup = None, False

        # Mediation runs whenever a personality is configured OR a reminder
        # must be woven in -- personality applies to every system response
        # again (deterministic executor confirmations included). Only a
        # mediation-inactive turn relays agent tokens straight through.
        should_mediate = (
            target_agent not in (CANCEL_INTERACTION_AGENT, NOISE_AGENT)
            and not source_is_stateless_task(task.context.source if task.context else None)
            and (bool(personality.strip()) or bool(reminder_text))
        )

        tokens_were_streamed = sc.relayed_tokens
        # Hedged agent speech (an action whose new state was not confirmed)
        # skips personality mediation and is only localized by the blocking
        # path below. Recovered speech does not come from the streamed agent;
        # relayed tokens were already spoken.
        verify_unconfirmed = sc.verify_unconfirmed and not recovered and not sc.relayed_tokens
        visual_response = None if recovered or sc.verify_unconfirmed else sc.visual_response
        # M-9: the streaming mediation branch requires a non-empty
        # personality. A reminder-only turn (no personality) falls through to
        # the blocking path, which appends the reminder to the agent's answer
        # instead of streaming the reminder as the sole token (replacing the
        # answer).
        use_streamed_mediation = (
            not recovered
            and not verify_unconfirmed
            and mediation_streaming_enabled
            and should_mediate
            and personality.strip()
            and full_speech.strip()
        )
        mediation_first_token_ms: float | None = None
        # Why a streamed mediation fell back (nothing emitted): "stall_timeout",
        # "stream_error" or "empty_output"; None when no fallback happened.
        mediation_fallback: str | None = None
        if use_streamed_mediation:
            # Stream mediated tokens to the client. The filter applies the
            # same aside/[FOLLOWUP] cleanup as the collected-text path (plus
            # Markdown marker removal) so no parenthetical, tag fragment or
            # marker reaches the token frames.
            mediated_tokens: list[str] = []
            mediation_failed = False
            speech_filter = StreamedSpeechFilter()
            # Stall guards: abort when the first mediated token takes too
            # long (includes provider connection setup and any reasoning
            # phase, which yields no content tokens) or the stream goes
            # silent between tokens.
            first_token_timeout = await _positive_float_setting("mediation.stream_first_token_timeout_sec", 15.0)
            idle_timeout = await _positive_float_setting("mediation.stream_idle_timeout_sec", 10.0)
            t_mediation_start = time.perf_counter()
            mediation_stream = self._mediate_response_stream(
                agent_speech=full_speech,
                user_text=user_text,
                agent_id=target_agent,
                language=language,
                span_collector=span_collector,
                reminder_text=reminder_text,
                allow_organic_followup=allow_organic_followup,
                **mediation_speaker_kwargs(task.context),
            )
            try:
                while True:
                    stall_timeout = idle_timeout if mediated_tokens else first_token_timeout
                    try:
                        async with asyncio.timeout(stall_timeout):
                            token = await anext(mediation_stream)
                    except StopAsyncIteration:
                        break
                    if not token:
                        continue
                    if mediation_first_token_ms is None:
                        mediation_first_token_ms = round((time.perf_counter() - t_mediation_start) * 1000, 2)
                    mediated_tokens.append(token)
                    emit = speech_filter.feed(token)
                    if emit:
                        yield {
                            "token": emit,
                            "done": False,
                            "conversation_id": conversation_id,
                        }
            except TimeoutError:
                logger.warning(
                    "Mediation stream stalled (%s) for %s; aborting stream",
                    "no first token" if not mediated_tokens else "token gap",
                    target_agent,
                )
                mediation_failed = True
                mediation_fallback = "stall_timeout"
            except MediationStreamError:
                mediation_failed = True
                mediation_fallback = "stream_error"
            finally:
                await mediation_stream.aclose()

            if not mediation_failed:
                # Flush the filter remainder (never a tag fragment) as one
                # final non-done token frame so no mediated text is lost. On
                # failure the remainder is dropped: the spoken stream is
                # already truncated and flushing could leak a partial tag.
                tail, _ = speech_filter.finish()
                if tail:
                    yield {
                        "token": tail,
                        "done": False,
                        "conversation_id": conversation_id,
                    }
            if speech_filter.emitted_chars == 0:
                # M-10: nothing reached the client -- fall back; the result
                # goes out as mediated_speech. A stream error or empty /
                # all-aside output uses the blocking mediation path; a stall
                # uses the deterministic fallback (no second mediation LLM
                # call against a provider that just stalled).
                use_streamed_mediation = False
                mediation_fallback = mediation_fallback or "empty_output"
            else:
                mediation_fallback = None

        # True only when mediated text actually went out as token frames.
        dispatch_span["metadata"]["mediation_streamed"] = bool(use_streamed_mediation)
        if mediation_first_token_ms is not None:
            dispatch_span["metadata"]["mediation_first_token_ms"] = mediation_first_token_ms
        if mediation_fallback is not None:
            dispatch_span["metadata"]["mediation_fallback"] = mediation_fallback

        if use_streamed_mediation:
            # Text was emitted: the turn is committed to the stream. Never
            # append fallback text and never send mediated_speech.
            tokens_were_streamed = True
            # Post-process the collected mediated text
            collected_mediated = "".join(mediated_tokens)
            mediated = strip_parenthetical_asides(collected_mediated) if collected_mediated.strip() else full_speech
            # Markers first, so a wrapped tag ("**[FOLLOWUP]**") is detected.
            mediated, followup = _strip_followup_tag(strip_markdown_markers(mediated))
            # The tag is always stripped, but it only counts when this call
            # allowed an organic follow-up question.
            followup = followup and bool(allow_organic_followup)
            if mediation_failed:
                # M-10: partial output was already spoken and cannot be
                # retracted; persist the ORIGINAL full speech so the turn
                # store / response cache never record the truncation.
                mediated = full_speech
                dispatch_span["metadata"]["mediation_truncated"] = True

            # Run post-mediation finalization inside the same ``return`` span
            # the blocking path records, so the cache store decision
            # (cache_stored_action / cache_stored_routing) is traced too.
            agent_speech = "".join(sc.collected_speech)
            async with _optional_span(span_collector, "return", agent_id="orchestrator") as ret_span:
                self._seed_return_span(ret_span, routed_to or target_agent, agent_speech, sc.speech_source)
                full_speech, vf_eff = await self._finalize_post_mediation(
                    task=task,
                    user_text=user_text,
                    target_agent=target_agent,
                    confidence=confidence,
                    condensed_task=condensed_task,
                    mediated_speech=mediated,
                    original_speech=agent_speech,
                    action_executed=sc.action_executed,
                    has_error=has_error,
                    span_collector=span_collector,
                    conversation_id=conversation_id,
                    language=language,
                    turns=turns,
                    classifications=classifications,
                    voice_followup_requested=sc.stream_voice_followup,
                    followup_choices=sc.followup_choices,
                    mediated_followup=followup,
                    routed_to=routed_to,
                    skip_response_cache=False,
                    used_origin_context=used_origin_context,
                    routing_entry_id=prelude.routing_entry_id,
                    ret_span=ret_span,
                    visual_response=None if mediation_failed else visual_response,
                )
        else:
            # Existing blocking path. The mediation probe was already
            # consumed above (has_error applied), so pass it through instead
            # of re-querying the calendar injector.
            full_speech, vf_eff = await self._finalize_single_agent_response(
                task=task,
                user_text=user_text,
                target_agent=target_agent,
                confidence=confidence,
                condensed_task=condensed_task,
                speech=full_speech,
                action_executed=sc.action_executed,
                has_error=has_error,
                span_collector=span_collector,
                conversation_id=conversation_id,
                language=language,
                turns=turns,
                classifications=classifications,
                voice_followup_requested=sc.stream_voice_followup,
                followup_choices=sc.followup_choices,
                routed_to=routed_to,
                mediation_agent=routed_to,
                skip_mediation_on_error=False,
                used_origin_context=used_origin_context,
                routing_entry_id=prelude.routing_entry_id,
                mediation_inputs=(reminder_text, allow_organic_followup),
                skip_mediation_llm=mediation_fallback == "stall_timeout",
                canned_code=canned_code,
                speech_source=sc.speech_source,
                # Relayed tokens were already spoken and cannot be replaced.
                localize_speech=(
                    not recovered and not sc.relayed_tokens and sc.speech_source in TEMPLATE_SPEECH_SOURCES
                ),
                verify_unconfirmed=verify_unconfirmed,
                visual_response=visual_response,
            )

        # Yield final done chunk; mediated_speech is only included when tokens
        # were not already streamed, avoiding duplicate TTS output.
        mediated_text = strip_markdown(full_speech)
        final_chunk: dict[str, Any] = {
            "token": "",
            "done": True,
            "conversation_id": conversation_id,
            "routed_to": routed_to,
            "sanitized": True,
        }
        if not tokens_were_streamed:
            final_chunk["mediated_speech"] = mediated_text
        if sc.stream_error:
            final_chunk["error"] = _stringify_error(sc.stream_error)
        if vf_eff:
            final_chunk["voice_followup"] = True
        if sc.action_executed:
            final_chunk["action_executed"] = sc.action_executed
        yield final_chunk

    async def _recover_failed_stream(
        self,
        agent_task: DispatchTask,
        target_agent: str,
        *,
        conversation_id: str,
        span_collector,
        reason: str,
        ha_action_started: bool,
        canned_speech: str,
        canned_code: str,
    ) -> tuple[str, str, Any, str | None]:
        """Recover a streaming turn that failed before any agent text arrived.

        Mirrors the non-streaming :class:`DispatchManager`: no re-dispatch
        once the agent's HA action started (double-execution guard), else
        one non-streaming send to the fallback agent, else the canned line.
        Returns ``(speech, routed_to, action_executed, canned_code)``;
        ``canned_code`` is ``None`` when the fallback agent answered.
        """
        if ha_action_started:
            logger.warning(
                "Streaming agent %s failed (%s) after an HA action started; skipping fallback re-dispatch",
                target_agent,
                reason,
            )
            return _CANNED_ACTION_UNCONFIRMED_SPEECH, target_agent, None, CANNED_CODE_ACTION_UNCONFIRMED
        if target_agent != FALLBACK_AGENT:
            fb_request = build_send_request(
                FALLBACK_AGENT,
                agent_task,
                request_id=conversation_id or "orchestrator-stream-fallback",
                span_collector=span_collector,
            )
            fb_result = await self._dispatch_fallback(fb_request, target_agent, span_collector, reason)
            if fb_result is not None:
                _fb_agent, fb_response = fb_result
                fb_data = DispatchManager.normalize_agent_result(fb_response, agent_id=FALLBACK_AGENT)
                fb_speech = (fb_data.get("speech") or "").strip()
                if fb_speech:
                    return fb_speech, FALLBACK_AGENT, fb_data.get("action_executed"), None
        return canned_speech, FALLBACK_AGENT, None, canned_code

    async def _should_send_filler(self, target_agent: str) -> bool:
        """Check if filler is enabled and the target agent is expected to be slow.

        Delegates to :class:`~app.agents.filler_coordinator.FillerCoordinator`;
        kept as a thin wrapper so direct unit tests and the in-place race
        orchestration (which reads it off the instance) keep working unchanged.
        """
        return await self._filler_coord.should_send_filler(target_agent)

    async def _should_start_speculative_filler(self) -> bool:
        """Check if filler generation may start before classification.

        Delegates to :class:`~app.agents.filler_coordinator.FillerCoordinator`.
        """
        return await self._filler_coord.should_start_speculative_filler()

    async def _get_filler_threshold_ms(self) -> int:
        """Read filler threshold from DB (live, not cached).

        Delegates to :class:`~app.agents.filler_coordinator.FillerCoordinator`.
        """
        return await self._filler_coord.get_filler_threshold_ms()

    async def _invoke_filler_agent(self, user_text: str, target_agent: str, language: str) -> str | None:
        """Call the filler-agent via the A2A dispatcher to generate a filler phrase.

        Delegates to :class:`~app.agents.filler_coordinator.FillerCoordinator`.
        Returns the filler text or None if generation fails.
        """
        return await self._filler_coord.invoke_filler_agent(user_text, target_agent, language)

    async def _execute_cached_action(self, cached_action) -> dict[str, Any] | None:
        return await self._cache_orchestrator.execute_cached_action(cached_action)

    @staticmethod
    def _is_background_turn(task: IngressTask | BackgroundTask) -> bool:
        ctx = task.context
        return bool(ctx and ctx.source == "background" and ctx.background_event is not None)

    async def _handle_background_turn(self, task: IngressTask | BackgroundTask) -> dict[str, Any]:
        ctx = task.context
        event = ctx.background_event if ctx else None
        if event is None:
            logger.warning(
                "Background turn missing event payload (code=%s, recoverable=%s)",
                "parse_error",
                True,
            )
            return {
                "speech": "",
                "error": "Missing background event payload.",
            }
        from app.agents.background_actions import handle_background_event

        return await handle_background_event(
            event,
            context=ctx,
            ha_client=self._ha_client,
            entity_index=self._entity_index,
            gateway=self._dispatcher,
        )

    async def _build_agent_descriptions(self) -> str:
        return await self._classification_engine.build_agent_descriptions()

    async def _classify(
        self,
        user_text: str,
        *,
        cache_result=None,
        conversation_id: str | None = None,
        span_collector=None,
        language: str = "en",
        allow_cache_lookup: bool = True,
        stateless_task: bool = False,
    ) -> tuple[list[tuple[str, str, float | None]], bool]:
        return await self._classification_engine.classify(
            user_text,
            cache_result=cache_result,
            conversation_id=conversation_id,
            span_collector=span_collector,
            language=language,
            allow_cache_lookup=allow_cache_lookup,
            call_llm=self._call_llm,
            load_prompt_async=self._load_prompt_async,
            get_turns=self._get_turns,
            stateless_task=stateless_task,
        )

    async def _parse_classification(self, response: str, original_text: str) -> list[tuple[str, str, float | None]]:
        return await self._classification_engine.parse_classification(response, original_text)

    async def _get_turns(self, conversation_id: str | None) -> list[dict[str, Any]]:
        return await self._conversation_manager.get_turns(conversation_id)

    async def _store_turn(
        self,
        conversation_id: str | None,
        user_text: str,
        assistant_text: str,
        agent_id: str | None = None,
        resolved_entities: list[dict[str, Any]] | None = None,
        user_id: str | None = None,
        language: str | None = None,
        source: str | None = None,
        memory_user_id: str | None = None,
        speaker_profile_id: int | None = None,
    ) -> None:
        await self._conversation_manager.store_turn(
            conversation_id,
            user_text,
            assistant_text,
            agent_id,
            resolved_entities=resolved_entities,
            user_id=user_id,
            language=language,
            source=source,
            memory_user_id=memory_user_id,
            speaker_profile_id=speaker_profile_id,
        )

    def _evict_stale_conversations(self) -> None:
        self._conversation_manager._evict_stale_conversations()

    async def _merge_responses(
        self,
        agent_responses: list[tuple[str, str, bool]],
        user_text: str,
        span_collector=None,
        reminder_text: str | None = None,
        failed_agents: list[str] | None = None,
        *,
        language: str | None = None,
        skipped_tasks: list[str] | None = None,
        speaker_name: str | None = None,
        speaker_source: str | None = None,
        allow_organic_followup: bool = False,
    ) -> tuple[str, bool]:
        """Merge multiple agent responses into a single natural answer.

        Delegates to :class:`~app.agents.mediation.MediationService`; kept as a
        thin wrapper so the ``PipelineDirector`` callback and the direct unit
        tests (``orch._merge_responses(...)``) keep working unchanged.
        """
        return await self._mediation.merge_responses(
            agent_responses,
            user_text,
            span_collector=span_collector,
            reminder_text=reminder_text,
            failed_agents=failed_agents,
            language=language,
            skipped_tasks=skipped_tasks,
            speaker_name=speaker_name,
            speaker_source=speaker_source,
            allow_organic_followup=allow_organic_followup,
        )

    @staticmethod
    def _format_fallback(agent_responses: list[tuple[str, str, bool]]) -> str:
        """Fallback formatting when LLM merge fails.

        Delegates to :class:`~app.agents.mediation.MediationService.format_fallback`;
        kept as a staticmethod so ``OrchestratorAgent._format_fallback(...)``
        (called by unit tests) keeps working unchanged.
        """
        return MediationService.format_fallback(agent_responses)

    async def _mediate_response(
        self,
        agent_speech: str,
        user_text: str,
        agent_id: str,
        language: str = "en",
        span_collector=None,
        reminder_text: str | None = None,
        allow_organic_followup: bool = False,
        speaker_name: str | None = None,
        speaker_source: str | None = None,
    ) -> tuple[str, bool]:
        """Optionally mediate the domain agent response with personality.

        Delegates to :class:`~app.agents.mediation.MediationService`; kept as a
        thin wrapper so direct unit tests (``orch._mediate_response(...)``) and
        internal call sites keep working unchanged. The service resolves its
        collaborators (personality cache, prompt loader, LLM client, mediation
        overrides) through this orchestrator at call time, preserving the
        ``patch.object(orch, ...)`` seams exercised by the tests.

        Returns:
            Tuple of (mediated_speech, followup_needed).
        """
        return await self._mediation.mediate_response(
            agent_speech,
            user_text,
            agent_id,
            language=language,
            span_collector=span_collector,
            reminder_text=reminder_text,
            allow_organic_followup=allow_organic_followup,
            speaker_name=speaker_name,
            speaker_source=speaker_source,
        )

    async def _mediate_response_stream(
        self,
        agent_speech: str,
        user_text: str,
        agent_id: str,
        language: str = "en",
        span_collector=None,
        reminder_text: str | None = None,
        allow_organic_followup: bool = False,
        speaker_name: str | None = None,
        speaker_source: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming variant of _mediate_response.

        Delegates to :class:`~app.agents.mediation.MediationService`; kept as a
        thin wrapper so direct unit tests (``orch._mediate_response_stream(...)``)
        keep working unchanged. Yields mediated tokens as the LLM generates them.
        The caller must collect tokens and run post-processing
        (strip_parenthetical_asides, [FOLLOWUP] detection) on the complete text.
        This method does NOT return the followup flag.
        """
        async with contextlib.aclosing(
            self._mediation.mediate_response_stream(
                agent_speech,
                user_text,
                agent_id,
                language=language,
                span_collector=span_collector,
                reminder_text=reminder_text,
                allow_organic_followup=allow_organic_followup,
                speaker_name=speaker_name,
                speaker_source=speaker_source,
            )
        ) as mediation_stream:
            async for token in mediation_stream:
                yield token

    @staticmethod
    def _strip_seq_rule(prompt: str) -> str:
        return ClassificationEngine.strip_seq_rule(prompt)
