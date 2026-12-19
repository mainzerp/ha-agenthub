"""Agent configuration models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

RequestSource = Literal["ha", "chat", "api", "openai", "background", "ai_task"]
BackgroundEventType = Literal[
    "alarm_notification",
    "timer_notification",
    "delayed_action",
    "sleep_media_stop",
    "voice_followup",
]

# Request sources whose clients render the answer as text only. Filler
# phrases (spoken "one moment" preambles) are never generated for them, and
# voice follow-up (re-opening a satellite microphone) is never requested.
# The OpenAI-compatible ``/v1`` ingress (Open WebUI) drops filler frames and
# has no microphone, so both would only cost latency and mislabel traces.
# AI-task turns (``/api/ai_task``) feed an automation, not a listener.
FILLER_EXEMPT_SOURCES: frozenset[str] = frozenset({"openai", "ai_task"})
VOICE_FOLLOWUP_EXEMPT_SOURCES: frozenset[str] = frozenset({"openai", "ai_task"})

# Request sources of stateless programmatic tasks (Home Assistant
# ``ai_task.generate_data`` via ``/api/ai_task``). Their result text is
# consumed by an automation: no action/routing cache read or write, no
# personality mediation, calendar reminder or organic closing question, no
# pending clarifying question, and no conversation history or session memory.
STATELESS_TASK_SOURCES: frozenset[str] = frozenset({"ai_task"})


def source_allows_filler(source: str | None) -> bool:
    """True when a request from ``source`` may receive a filler phrase."""
    return source not in FILLER_EXEMPT_SOURCES


def source_allows_voice_followup(source: str | None) -> bool:
    """True when a request from ``source`` may request a voice follow-up."""
    return source not in VOICE_FOLLOWUP_EXEMPT_SOURCES


def source_is_stateless_task(source: str | None) -> bool:
    """True when ``source`` is a stateless programmatic task (see ``STATELESS_TASK_SOURCES``)."""
    return source in STATELESS_TASK_SOURCES


# Canonical agent identifiers used across the orchestration pipeline.
FALLBACK_AGENT = "general-agent"
# cancel-interaction is a pipeline-level directive, not a real agent.
# It signals that the user wants to abort the current voice/chat turn.
CANCEL_INTERACTION_AGENT = "cancel-interaction"
# noise is a pipeline-level directive, not a real agent. It marks utterances
# that carry no request for this assistant at all (background chatter,
# TV/radio bleed-through, contextless fragments) and produces a silent,
# action-free response.
NOISE_AGENT = "noise"
# Agents that are internal to the orchestrator pipeline and should not be
# exposed as routable targets or stored in routing/action caches.
# AI-task helpers: LLM config rows (``agent_configs``) used by the
# ``/api/ai_task`` route for the image-description pre-step and the
# structured-output formatter. They are never registered as A2A agents.
TASK_HELPER_AGENTS: frozenset[str] = frozenset({"vision-agent", "task-formatter"})
INTERNAL_ONLY_AGENTS: frozenset[str] = frozenset({"orchestrator", "rewrite-agent", "filler-agent"}) | TASK_HELPER_AGENTS


class BackgroundEvent(BaseModel):
    """Structured internal event carried by a background orchestrator turn."""

    event_type: BackgroundEventType
    payload: dict[str, Any] = Field(default_factory=dict)


# Value of the ``delivery`` key in a background-turn result when a notification could not reach Home Assistant at all
# (no request left this process). The timer scheduler retries such a ring; without the key the turn was attempted.
BACKGROUND_DELIVERY_HA_UNREACHABLE = "ha_unreachable"


class AgentCard(BaseModel):
    """A2A agent card describing agent capabilities."""

    agent_id: str
    name: str
    description: str
    skills: list[str] = Field(default_factory=list)
    input_types: list[str] = Field(default_factory=lambda: ["text/plain"])
    output_types: list[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
    endpoint: str = Field("", description="Agent endpoint URL (local:// for in-process)")
    expected_latency: str = Field("low", description="Expected response latency: low, medium, high")
    # P2-2 (FLOW-TIMEOUT-1): per-agent dispatch timeout override. ``None``
    # falls back to the orchestrator's ``a2a.default_timeout`` setting.
    # Long-running agents (general/web search, MCP-tool reasoning) should
    # set this to 20-60s; deterministic device agents leave it ``None`` so
    # the 5s default applies. Operators can further override per agent_id
    # via the ``agent.dispatch_timeout.<agent_id>`` settings key.
    timeout_sec: float | None = Field(
        None,
        description="Per-agent dispatch timeout in seconds (None = use orchestrator default).",
    )


class AgentConfig(BaseModel):
    """Agent runtime configuration loaded from SQLite."""

    agent_id: str
    enabled: bool = True
    model: str | None = None
    timeout: int = 5
    max_iterations: int = 3
    temperature: float = 0.2
    max_tokens: int = 1024
    description: str | None = None
    reasoning_effort: str | None = None


class IngressTask(BaseModel):
    """Task received at the orchestrator boundary carrying raw user input."""

    model_config = {"arbitrary_types_allowed": True}

    description: str = Field(..., description="Raw sanitized user input")
    conversation_id: str | None = None
    context: TaskContext | None = None

    # Runtime-only: not serialized, not included in model_dump()
    span_collector: Any = Field(default=None, exclude=True)


class DispatchTask(BaseModel):
    """Task dispatched from orchestrator to a specialized agent via A2A."""

    model_config = {"arbitrary_types_allowed": True}

    description: str = Field(..., description="Condensed task with preserved entity names")
    conversation_id: str | None = None
    context: TaskContext | None = None

    # Runtime-only: not serialized, not included in model_dump()
    span_collector: Any = Field(default=None, exclude=True)


class BackgroundTask(BaseModel):
    """Background-event envelope dispatched to the orchestrator.

    Carries no text fields; the event payload lives on
    ``context.background_event`` and the background-turn contract is
    enforced by ``OrchestratorAgent._is_background_turn``.
    """

    model_config = {"arbitrary_types_allowed": True}

    conversation_id: str | None = None
    context: TaskContext | None = None

    # Runtime-only: not serialized, not included in model_dump()
    span_collector: Any = Field(default=None, exclude=True)


class LastEntity(BaseModel):
    """A recently resolved entity carried as a slim recency hint.

    ENTITY_RES_REDESIGN Phase 6: ids + names + turn index only -- no
    states. Recorded by the orchestrator from successful
    ``TaskResult.action_executed`` results and injected into the dispatch
    context so agents can resolve anaphoric follow-ups ("turn it off").
    When the agent LLM echoes one of these ids as ``entity_id`` it passes
    the same fail-closed validation gate (domain + index existence +
    visibility) as any other LLM-picked id before execution; explicit
    exact matches always win over this recency hint.
    """

    entity_id: str
    friendly_name: str = ""
    turn_index: int = 0


class SpeakerContext(BaseModel):
    """Speaker recognized by voice for an Assist turn.

    Context only: an unverified voice match never changes ``user_id``,
    entity visibility or any authorization decision.
    """

    status: str
    profile_id: int | None = None
    name: str | None = None
    ha_user_id: str | None = None
    score: float | None = None


class TaskContext(BaseModel):
    """Context propagated with an agent task."""

    conversation_turns: list[dict] = Field(default_factory=list)
    # ENTITY_RES_REDESIGN Phase 6: recently resolved entities (most recent
    # first) for anaphora resolution. Populated by the orchestrator from
    # the conversation store; read-only context for agents.
    last_entities: list[LastEntity] = Field(default_factory=list)
    device_id: str | None = None
    area_id: str | None = None
    # FLOW-CTX-1 (0.18.6): human-readable counterparts to device_id /
    # area_id for speech + trace UI. IDs remain the authoritative key
    # for any comparison / visibility logic.
    device_name: str | None = None
    area_name: str | None = None
    user_id: str | None = None
    # FLOW-CTX-1 (0.18.6): request origin. "ha" = voice satellite via
    # HA integration, "chat" = dashboard chat UI, "api" = raw REST/WS
    # without the HA wrapper, "openai" = OpenAI-compatible ``/v1`` API
    # (e.g. Open WebUI; text chat, no satellite), "ai_task" = HA AI-task
    # entity via ``/api/ai_task`` (automation, no listener). Agents use this to disambiguate
    # phrasings like "hier" (ambiguous in chat, resolvable for
    # a satellite in a known area).
    source: RequestSource = "api"
    # False when the client cannot send a follow-up turn on the same
    # conversation id (OpenAI-compatible request without
    # ``X-OpenWebUI-Chat-Id``): sensitive actions are then refused instead
    # of asking for approval (see ``app.agents.approval_gate``).
    conversation_resumable: bool = True
    language: str = "en"
    background_event: BackgroundEvent | None = None
    sequential_send: bool = False
    timezone: str = "UTC"
    location_name: str = ""
    local_time: str = ""
    injection_detected: bool = False
    # Set by the conversation routes when the utterance is only a configured
    # wake word (``voice.wake_words``) plus whitespace/punctuation. The
    # orchestrator finalizes such a turn as noise without classification.
    wake_word_only: bool = False
    # Session memory: serialized MemoryMatch dicts from the prelude overlap
    # search (cache-miss path only). Read-only context for the General
    # Agent's system-prompt injection; None = no memory for this turn.
    memory_context: list[dict] | None = None
    # Follow-up signal: set on the single turn that answers a pending
    # clarifying question. Populated by the orchestrator prelude from the
    # ConversationManager pending-question map (single-shot consume);
    # read-only context for classification and agents.
    pending_question: str | None = None
    is_followup: bool = False
    # The orchestrator supplied a topic from another room. Climate may only answer weather queries.
    topic_continuation: bool = False
    # Speaker identification: set by the orchestrator prelude only for an
    # identified voice match. Prompt context only -- never authorization.
    speaker: SpeakerContext | None = None
    # Requesting person: the ``person.*`` entity linked to ``user_id`` and
    # its friendly name, resolved once per turn by the orchestrator prelude
    # (cache-miss path). Personalization wording only -- never visibility,
    # authorization or audit; ``user_id`` stays the request user.
    requester_person: str | None = None
    requester_name: str | None = None
    # AI task (``source="ai_task"``): description of the task's image
    # attachments produced by the vision pre-step. Untrusted prompt context
    # (it describes camera content); the image bytes never enter a task.
    attachment_description: str | None = None


class ExecutedCommand(BaseModel):
    """Canonical Home Assistant command confirmed by an executor."""

    domain: str = Field(..., min_length=1)
    service: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    service_data: dict = Field(default_factory=dict)


class ActionExecuted(BaseModel):
    """Result of a Home Assistant action execution."""

    action: str = Field(..., description="HA action name (e.g. turn_on, turn_off)")
    entity_id: str = Field(..., description="Target entity ID (e.g. light.kitchen)")
    success: bool = Field(True, description="Whether the action succeeded")
    new_state: str | None = Field(None, description="Entity state after action")
    cacheable: bool = Field(True, description="Whether response may be stored in the response cache")
    noop: bool = Field(
        False,
        description="True when the executor short-circuited because the entity was already in the target state",
    )
    # P1-5: non-entity service payload parameters (brightness, color_temp,
    # rgb_color, transition, volume_level, ...). The orchestrator
    # replays a whitelisted subset of this on a response-cache hit so
    # that "turn on bedroom light at 30 percent" no longer falls back
    # to a plain ``turn_on`` on the next hit.
    service_data: dict = Field(
        default_factory=dict,
        description="Structured service_data parameters passed to the HA call",
    )
    # Optional executor-audited command.  Unlike ``action`` this identifies
    # the actual HA domain/service and payload used for the live call.
    executed_command: ExecutedCommand | None = None
    # Multi-action turns: every entity acted on this turn (deduped, in
    # execution order). ``entity_id`` still carries the first action's
    # target; this list is only populated when a turn executed several
    # action blocks.
    entity_ids: list[str] = Field(
        default_factory=list,
        description="All entity IDs acted on this turn; populated when a turn executed multiple actions",
    )
    # Explicit multi-action signal for the cache store path: True on the
    # headline result whenever the turn executed more than one action
    # block, regardless of how many distinct (or successful) entities
    # remain in ``entity_ids``. A single CachedAction cannot replay N
    # service calls, so such turns are never action-cached.
    multi_action: bool = Field(
        False,
        description="True when the turn executed more than one action block; such turns are never action-cached",
    )


class AgentErrorCode(StrEnum):
    """Structured error codes for agent failures."""

    ENTITY_NOT_FOUND = "entity_not_found"
    ACTION_FAILED = "action_failed"
    HA_UNAVAILABLE = "ha_unavailable"
    LLM_ERROR = "llm_error"
    LLM_EMPTY_RESPONSE = "llm_empty_response"
    TIMEOUT = "timeout"
    PARSE_ERROR = "parse_error"
    AGENT_NOT_FOUND = "agent_not_found"
    INTERNAL = "internal"


class AgentError(BaseModel):
    """Structured error returned by an agent."""

    code: AgentErrorCode
    message: str
    recoverable: bool = True


class TaskResult(BaseModel):
    """Standardized result returned by all agents from handle_task().

    Backward compatible: .model_dump() produces the same dict shape
    that agents previously returned manually.
    """

    speech: str = Field(..., description="Natural language response text")
    action_executed: ActionExecuted | None = Field(None, description="HA action result if an action was performed")
    # Multi-action turns: per-action results in execution order. Set only
    # when a single agent turn executed several action blocks;
    # single-action turns report via ``action_executed`` only.
    actions_executed: list[ActionExecuted] | None = Field(
        None,
        description="Full per-action results; set only when a single agent turn executed multiple actions",
    )
    metadata: dict = Field(default_factory=dict, description="Agent-specific metadata")
    error: AgentError | None = Field(None, description="Structured error if the agent encountered a problem")
    # When True and the request came from HA voice (``source == \"ha\"``), the
    # orchestrator re-opens Assist STT on the origin satellite after TTS.
    voice_followup: bool = Field(
        False,
        description="Ask orchestrator to trigger satellite listen-after-response (HA voice only)",
    )
    directive: str | None = Field(
        None,
        description="Optional transport directive emitted by an agent, such as timer-native delegation.",
    )
    reason: str | None = Field(
        None,
        description="Optional reason paired with a transport directive.",
    )
