"""Intent classification engine extracted from OrchestratorAgent.

Handles LLM-based intent classification, classification parsing,
agent description building, and classification repair.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import litellm

from app.agents.agent_registry import CachedAgentRegistry
from app.agents.base import UNTRUSTED_DATA_NOTE, UNTRUSTED_TEXT_MAX_CHARS, sanitize_untrusted_text, wrap_untrusted_data
from app.agents.cache_orchestrator import routing_hit_is_still_valid
from app.agents.speaker_topics import TOPIC_MARKER, classification_topic
from app.agents.turn_scope import turns_are_fresh
from app.analytics.tracer import _optional_span
from app.cache.cache_manager import CacheManager
from app.llm.client import LLMError
from app.models.agent import CANCEL_INTERACTION_AGENT, FALLBACK_AGENT, INTERNAL_ONLY_AGENTS, NOISE_AGENT

logger = logging.getLogger(__name__)

# Classifier decision marker: the line answers the pending clarifying
# question and must go to the agent that asked it (follow-up pinning).
ANSWER_MARKER = "[ANSWER]"

# Context line for stateless-task sources (``/api/ai_task``): a context fact for
# the classifier LLM, not a routing rule. Device actions from a task still route
# to the device agents; the LLM decides.
STATELESS_TASK_HINT = (
    "This message is a task sent by an automation, not typed by a person, and the automation expects a text "
    "result. Route it to a device agent only when the task asks to act on a device or read a device's state, "
    "not merely because it mentions a device, a room or a media activity as the subject of the text to write. "
    "When condensing a writing task, keep all output constraints in its description, including the exact item count, "
    "length, format, tone and exclusions. These apply to this result even when stated as a standing instruction."
)

# Leads the follow-up hint: a complete command given while a clarifying question
# is open must reach its own agent with its own action. The classifier LLM decides.
_NEW_REQUEST_FIRST_HINT = (
    "Work through these steps in order. (1) When the question asks for content to remember or pass on, such as a "
    "reminder text or the wording of a message, the message is that content and answers the question, even when it "
    "reads like a command. (2) Otherwise decide whether the message is a complete request of its own: it names an "
    "action and a target and could be carried out if the question had never been asked. It is a new request when its "
    "action verb differs from the verb in the question or when another agent handles it, even if the question offered "
    "other devices or openly asked what to do. The user may be repeating a request that the assistant misunderstood: "
    "a reply that found no such device, or that named another action, shows that the earlier agent was wrong and is "
    "no precedent. Classify a new request by its own action verb alone, as if it were the first message, and write "
    "that same verb in the condensed task. (3)"
)

# Agents a pending question can never be pinned to: pseudo-agents and the
# delivery-only send-agent (it needs a content partner).
_UNPINNABLE_AGENTS = frozenset({CANCEL_INTERACTION_AGENT, NOISE_AGENT, "send-agent"})

# English system lines raised as _RecoverableClassificationError; the
# orchestrator localizes them into the turn language before speaking.
_NO_AGENT_MESSAGE = "I couldn't determine the right agent for that request."
_NO_CONTENT_MESSAGE = "I couldn't determine what content to deliver."

# "<agent-id> (<nn>%): <condensed task>". The condensed task may be empty
# (e.g. ``noise (85%):``); empty text falls back to the original utterance.
_CLASSIFICATION_LINE_RE = re.compile(r"^([\w-]+)\s*\((\d+)%?\)\s*:\s*(.*)$", re.DOTALL)
# Agent-id part of a line that only parsed via the ":" fallback but still
# carries a confidence suffix, e.g. ``noise (85 %)``.
_AGENT_CONFIDENCE_SUFFIX_RE = re.compile(r"^([\w-]+)\s*\(\s*(\d+)\s*%?\s*\)$")


class _RecoverableClassificationError(RuntimeError):
    def __init__(self, message: str, *, code: str = "parse_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def _sanitize_condensed(
    condensed: str,
    fragment_re: re.Pattern[str] | None,
    original_line: str,
) -> str:
    """Strip embedded ``<known-agent> (NN%):`` fragments from a condensed task.

    The classification LLM occasionally repeats its own header inside the
    condensed task body (e.g. ``"climate-agent (96%): living room
    temperatureclimate-agent (96%): living room temperature"``). Reject
    those fragments and collapse verbatim back-to-back repetitions so the
    routed agent sees a clean, single-statement task.
    """
    if not condensed or fragment_re is None:
        return condensed
    original = condensed

    parts = fragment_re.split(condensed)
    text_segments = [parts[0], *parts[2::2]]
    text_segments = [seg.strip(" ;|,-") for seg in text_segments if seg and seg.strip()]

    seen: set[str] = set()
    ordered: list[str] = []
    for seg in text_segments:
        if seg not in seen:
            seen.add(seg)
            ordered.append(seg)

    if ordered:
        cleaned = ordered[0]
        half = len(cleaned) // 2
        while half > 0 and cleaned[:half] == cleaned[half : 2 * half] and cleaned[half:].startswith(cleaned[:half]):
            cleaned = cleaned[:half].rstrip()
            half = len(cleaned) // 2
    else:
        cleaned = condensed

    if cleaned != original:
        logger.warning(
            "Sanitized embedded classification fragments from condensed task: %s -> %s",
            repr(original_line[:200]),
            repr(cleaned[:200]),
        )
    return cleaned


class ClassificationEngine:
    """LLM-based intent classification and description building."""

    def __init__(
        self,
        agent_registry: CachedAgentRegistry,
        cache_manager: CacheManager | None = None,
        call_llm: Callable[..., Awaitable[str]] | None = None,
        load_prompt_async: Callable[[str], Awaitable[str]] | None = None,
        get_turns: Callable[[str | None], Awaitable[list[dict[str, Any]]]] | None = None,
        wrap_user_input: Callable[[str], str] | None = None,
        append_conversation_turn_messages: Callable[[list[dict], list[dict], Any], None] | None = None,
        entity_index: Any | None = None,
        get_pending_agent: Callable[[str | None], str | None] | None = None,
        get_pending_choices: Callable[[str | None, str], tuple[str, ...]] | None = None,
    ) -> None:
        self._agent_registry = agent_registry
        self._cache_manager = cache_manager
        self._call_llm = call_llm
        self._load_prompt_async = load_prompt_async
        self._get_turns = get_turns
        self._wrap_user_input = wrap_user_input or (lambda x: x)
        self._append_conversation_turn_messages = append_conversation_turn_messages or (lambda msgs, turns, **kw: None)
        self._entity_index = entity_index
        # Follow-up pinning: returns the agent that asked the clarifying
        # question consumed by the current turn (None when unknown).
        self._get_pending_agent = get_pending_agent
        self._get_pending_choices = get_pending_choices

    async def _get_known_agents(self) -> set[str]:
        return await self._agent_registry.get_known_agents()

    async def _routing_cache_hit_is_valid(self, agent_id: str, entity_ids: list[str] | None) -> bool:
        """Validate a routing-cache hit: agent registered and entities visible."""
        return await routing_hit_is_still_valid(
            agent_id,
            entity_ids,
            agent_registry=self._agent_registry,
            entity_index=self._entity_index,
        )

    @property
    def agent_registry(self) -> CachedAgentRegistry:
        return self._agent_registry

    @staticmethod
    def cancel_interaction_description_line() -> str:
        return (
            "- cancel-interaction: User dismisses or aborts ONLY the current voice/chat turn "
            "(nevermind, forget it, scratch that, no thanks, stop as in stop talking; "
            "the same dismissals in any language, never device control). "
            "NOT for canceling timers, alarms, or media playback—route those to timer-agent, "
            "music-agent, etc."
        )

    @staticmethod
    def noise_description_line() -> str:
        return (
            "- noise: utterance carries NO request or question for this assistant "
            "(background chatter, TV/radio bleed-through, mid-sentence fragments "
            "with no actionable intent). Only when the text forms no plausible "
            "request or question GIVEN the conversation context. Never for real "
            "commands or questions, answers to a pending follow-up, or "
            "explicit dismissals (those go to cancel-interaction)."
        )

    async def build_agent_descriptions(self) -> str:
        """Build agent list for classification prompt from registered AgentCards."""
        cancel_line = self.cancel_interaction_description_line()
        noise_line = self.noise_description_line()
        if self._agent_registry is not None:
            cards = await self._agent_registry.list_agents()
        else:
            cards = []
        if not cards:
            return (
                "- general-agent: fallback for general questions and unroutable requests\n"
                + cancel_line
                + "\n"
                + noise_line
            )

        lines = []
        for card in cards:
            if card.agent_id in INTERNAL_ONLY_AGENTS:
                continue
            skills_str = ", ".join(card.skills) if card.skills else ""
            if skills_str:
                lines.append(f"- {card.agent_id}: {card.description} (skills: {skills_str})")
            else:
                lines.append(f"- {card.agent_id}: {card.description}")
        if not lines:
            lines.append("- general-agent: fallback for general questions and unroutable requests")
        return "\n".join(lines) + "\n" + cancel_line + "\n" + noise_line

    @staticmethod
    def strip_seq_rule(prompt: str) -> str:
        """Remove the sequential delivery blocks when send-agent is unavailable.

        Markers must match the blocks in ``prompts/orchestrator.txt``:
        ``SEQUENTIAL DELIVERY RULE:`` ... ``END SEQUENTIAL DELIVERY RULE`` and
        ``SEQUENTIAL DELIVERY EXAMPLE:`` ... ``END SEQUENTIAL DELIVERY EXAMPLE``.
        """
        for start_marker, end_marker in (
            ("SEQUENTIAL DELIVERY RULE:", "END SEQUENTIAL DELIVERY RULE"),
            ("SEQUENTIAL DELIVERY EXAMPLE:", "END SEQUENTIAL DELIVERY EXAMPLE"),
        ):
            start_idx = prompt.find(start_marker)
            end_idx = prompt.find(end_marker)
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                prompt = prompt[:start_idx] + prompt[end_idx + len(end_marker) :]
        return prompt

    @staticmethod
    def examples_prompt_name(language: str | None) -> str:
        """Few-shot examples prompt name for the given language, default English."""
        lang = (language or "en").strip().lower().split("-", 1)[0]
        return f"orchestrator_examples_{lang}" if lang else "orchestrator_examples_en"

    @staticmethod
    async def _load_agent_examples(load_prompt: Callable[[str], Awaitable[str]], language: str | None) -> str:
        """Load language-specific few-shot examples, falling back to English."""
        name = ClassificationEngine.examples_prompt_name(language)
        try:
            return await load_prompt(name)
        except (FileNotFoundError, OSError):
            if name == "orchestrator_examples_en":
                raise
            logger.warning("No orchestrator examples for language, falling back to English: %s", name)
            return await load_prompt("orchestrator_examples_en")

    async def classify(
        self,
        user_text: str,
        *,
        cache_result=None,
        conversation_id: str | None = None,
        span_collector=None,
        language: str = "en",
        allow_cache_lookup: bool = True,
        call_llm: Callable[..., Awaitable[str]] | None = None,
        load_prompt_async: Callable[[str], Awaitable[str]] | None = None,
        get_turns: Callable[[str | None], Awaitable[list[dict[str, Any]]]] | None = None,
        prefetched_turns: list[dict[str, Any]] | None = None,
        pending_question: str | None = None,
        stateless_task: bool = False,
    ) -> tuple[list[tuple[str, str, float | None]], bool]:
        """Classify user intent and produce a condensed task.

        The condensed task is a clear, actionable English description of
        what the agent should do. All entity/device/room/location names
        from the user's original text are preserved EXACTLY (verbatim,
        never translated or normalized).

        Args:
            user_text: The raw user input.
            cache_result: Optional pre-computed CacheResult from handle_task.
            prefetched_turns: P3 -- conversation turns already fetched by the
                pipeline prelude; when given, the duplicate ``get_turns``
                fetch is skipped.
            stateless_task: the turn is a stateless programmatic task
                (``source_is_stateless_task``); the classifier prompt then
                carries :data:`STATELESS_TASK_HINT`. Such turns never read or
                write the routing cache, so the hint cannot leak into it.

        Returns:
            (classifications, routing_cached) where classifications is a list
            of (target_agent_id, condensed_task, confidence) tuples.
        """
        _call_llm = call_llm or self._call_llm
        _load_prompt = load_prompt_async or self._load_prompt_async
        _get_turns_fn = get_turns or self._get_turns
        pending_agent = await self._resolve_pending_agent(conversation_id) if pending_question else None
        t_start = time.perf_counter()
        async with _optional_span(span_collector, "classify.agents", agent_id="orchestrator") as subspan:
            await self._get_known_agents()
            subspan["span_name"] = "classify.agents"
            subspan["status"] = "ok"
        t_agents = time.perf_counter()

        async with _optional_span(span_collector, "classify.cache_lookup", agent_id="orchestrator") as subspan:
            if pending_question:
                # Follow-up signal: an answer to a pending clarifying
                # question must always go through LLM classify with the
                # merge hint -- a routing-cache hit would short-circuit
                # classification and lose the merge.
                logger.debug("Bypassing routing cache for pending clarifying question: '%s'", user_text[:80])
            elif cache_result is not None:
                if cache_result.hit_type == "routing_hit" and cache_result.agent_id:
                    if (
                        cache_result.agent_id in ("send-agent", NOISE_AGENT)
                        or cache_result.agent_id in INTERNAL_ONLY_AGENTS
                    ):
                        logger.debug(
                            "Ignoring invalid routing cache hit: %s for '%s'", cache_result.agent_id, user_text[:80]
                        )
                    elif await self._routing_cache_hit_is_valid(cache_result.agent_id, cache_result.entity_ids):
                        logger.debug("Routing cache hit: %s for '%s'", cache_result.agent_id, user_text[:80])
                        condensed = user_text
                        subspan["span_name"] = "classify.cache_lookup"
                        subspan["status"] = "ok"
                        return [(cache_result.agent_id, condensed, 1.0)], True
                    else:
                        logger.debug(
                            "Rejecting stale routing cache hit: %s for '%s'",
                            cache_result.agent_id,
                            user_text[:80],
                        )
            elif allow_cache_lookup and self._cache_manager:
                try:
                    cache_result = await self._cache_manager.process(
                        user_text,
                        language=language,
                    )
                    if cache_result.hit_type == "routing_hit" and cache_result.agent_id:
                        if (
                            cache_result.agent_id in ("send-agent", NOISE_AGENT)
                            or cache_result.agent_id in INTERNAL_ONLY_AGENTS
                        ):
                            logger.debug(
                                "Ignoring invalid routing cache hit: %s for '%s'",
                                cache_result.agent_id,
                                user_text[:80],
                            )
                        elif await self._routing_cache_hit_is_valid(cache_result.agent_id, cache_result.entity_ids):
                            logger.debug("Routing cache hit: %s for '%s'", cache_result.agent_id, user_text[:80])
                            condensed = user_text
                            subspan["span_name"] = "classify.cache_lookup"
                            subspan["status"] = "ok"
                            return [(cache_result.agent_id, condensed, 1.0)], True
                        else:
                            logger.debug(
                                "Rejecting stale routing cache hit: %s for '%s'",
                                cache_result.agent_id,
                                user_text[:80],
                            )
                except Exception:
                    logger.warning("Routing cache check failed, proceeding with LLM", exc_info=True)
            subspan["span_name"] = "classify.cache_lookup"
            subspan["status"] = "ok"
        t_cache = time.perf_counter()

        if _load_prompt is None or _call_llm is None:
            return [(FALLBACK_AGENT, user_text, 0.0)], False

        async with _optional_span(
            span_collector, "classify.prompt_and_descriptions", agent_id="orchestrator"
        ) as subspan:
            system_prompt_template = await _load_prompt("orchestrator")
            agent_descriptions = await self.build_agent_descriptions()
            agent_examples = await self._load_agent_examples(_load_prompt, language)
            subspan["span_name"] = "classify.prompt_and_descriptions"
            subspan["status"] = "ok"
        t_prompt = time.perf_counter()
        lang = (language or "").strip().lower()
        if lang and lang != "en":
            language_hint = (
                f"User language hint: the user message is in '{lang}'. Write the condensed task in '{lang}'."
            )
        else:
            language_hint = ""
        system_prompt = (
            system_prompt_template.replace("{agent_descriptions}", agent_descriptions)
            .replace("{language_hint}", language_hint)
            .replace("{agent_examples}", agent_examples)
        )
        if "send-agent" not in agent_descriptions:
            system_prompt = self.strip_seq_rule(system_prompt)
        messages = [
            {"role": "system", "content": system_prompt},
        ]

        async with _optional_span(span_collector, "classify.conversation_turns", agent_id="orchestrator") as subspan:
            if prefetched_turns is not None:
                turns = prefetched_turns
            elif _get_turns_fn is not None:
                turns = await _get_turns_fn(conversation_id)
            else:
                turns = []
            previous_agent_hint = ""
            # The current request has priority: an older history is
            # background only and gets no previous-agent routing hint
            # (unless a clarifying question is still open).
            history_fresh = bool(pending_question) or turns_are_fresh(turns)
            subspan["metadata"]["history_fresh"] = history_fresh
            if turns and not history_fresh:
                previous_agent_hint = (
                    "The conversation history is older and background information only. Classify the "
                    "final user message on its own; use the history only to resolve an explicit reference "
                    "in it."
                )
            elif turns:
                for turn in reversed(turns):
                    if turn.get("role") == "assistant":
                        agent_id_turn = turn.get("agent_id")
                        if agent_id_turn:
                            previous_agent_hint = f"The previous turn was handled by {agent_id_turn}. "
                            # An open question has its own rules in the follow-up hint.
                            previous_agent_hint += (
                                "This matters only when the final message answers the open question below."
                                if pending_question
                                else "Route follow-ups to the same agent unless the user clearly changes subject."
                            )
                        break
            messages[0]["content"] = messages[0]["content"].replace("{previous_agent_hint}", previous_agent_hint)
            followup_hint = ""
            if pending_question:
                options = (
                    self._get_pending_choices(conversation_id, pending_question)
                    if pending_agent and self._get_pending_choices
                    else ()
                )
                context: dict[str, Any] = {
                    "question": sanitize_untrusted_text(pending_question, UNTRUSTED_TEXT_MAX_CHARS)
                }
                if options:
                    context["offered_choices"] = [sanitize_untrusted_text(name) for name in options]
                subspan["metadata"]["offered_choice_count"] = len(options)
                followup_hint = (
                    f"The assistant asked this clarifying question. {UNTRUSTED_DATA_NOTE}\n"
                    f"{wrap_untrusted_data(json.dumps(context, ensure_ascii=False))}\n"
                    f"{_NEW_REQUEST_FIRST_HINT} "
                    "Otherwise, if the user's message plausibly answers it, merge the answer with the earlier "
                    "request into ONE condensed task for the same agent. If the message is unrelated "
                    "background chatter that does not answer the question, route to noise instead."
                )
                if options:
                    followup_hint += (
                        " Before switching topics, compare how the reply sounds with the distinctive parts of "
                        "the offered names in the user's language. Speech recognition can split or merge words. "
                        "When one choice clearly fits the sound and context, use its offered name verbatim in the "
                        "merged task with the original action and constraints. Use the actual question for ordinals. "
                        "If several fit, request clarification without guessing a device. A clear new request, "
                        "cancellation or noise still takes precedence."
                    )
                if pending_agent:
                    followup_hint += (
                        f" The question was asked by {pending_agent}. When the user's message answers it "
                        f"(including a short yes/no or a choice), output exactly ONE line prefixed with "
                        f"{ANSWER_MARKER}: {ANSWER_MARKER} {pending_agent} (<confidence>%): <merged condensed task>. "
                        f"Never use {ANSWER_MARKER} for a clearly new request, a dismissal, or noise -- "
                        "classify those normally."
                    )
            messages[0]["content"] = messages[0]["content"].replace("{followup_hint}", followup_hint)
            task_source_hint = STATELESS_TASK_HINT if stateless_task else ""
            if "{task_source_hint}" in messages[0]["content"]:
                messages[0]["content"] = messages[0]["content"].replace("{task_source_hint}", task_source_hint)
            elif task_source_hint:
                messages[0]["content"] += "\n\n" + task_source_hint
            topic = classification_topic.get() if not pending_question and not stateless_task else None
            if topic:
                # This exchange is classifier context only. It never becomes local history.
                messages[0]["content"] += "\n\n" + await _load_prompt("speaker_topic")
                turns = [
                    {"role": "user", "content": topic.question},
                    {"role": "assistant", "content": topic.answer},
                ]
            if turns:
                self._append_conversation_turn_messages(messages, turns, max_content_length=300)
            subspan["span_name"] = "classify.conversation_turns"
            subspan["status"] = "ok"
        messages.append({"role": "user", "content": self._wrap_user_input(user_text)})
        t_turns = time.perf_counter()

        try:
            async with _optional_span(span_collector, "llm_call", agent_id="orchestrator") as llm_span:
                response = await _call_llm(messages, span_collector=span_collector)
                llm_span["metadata"]["model"] = "orchestrator"
                llm_span["metadata"]["routing_cached"] = False
            t_llm = time.perf_counter()
            async with _optional_span(
                span_collector, "classify.parse_and_sanitize", agent_id="orchestrator"
            ) as subspan:
                logger.info("Classification LLM response for '%s': %s", user_text[:60], repr(response[:300]))
                if topic and response and response.lstrip().startswith(TOPIC_MARKER):
                    line = response.lstrip().removeprefix(TOPIC_MARKER).strip()
                    continued = await self.parse_classification(line, user_text)
                    if len(continued) != 1 or continued[0][0] not in ("general-agent", "climate-agent"):
                        raise _RecoverableClassificationError("Please repeat the full request.")
                    topic.used = True
                    subspan["metadata"]["topic_continuation"] = True
                    return continued, False
                pinned = await self._pin_pending_answer(response, user_text, pending_agent) if pending_agent else None
                if pinned is not None:
                    classifications = pinned
                    subspan["metadata"]["followup_pinned_to"] = pending_agent
                else:
                    classifications = await self.parse_classification(response, user_text)
                    classifications, _was_repaired = await self.sanitize_or_repair_classifications(
                        classifications,
                        user_text=user_text,
                        conversation_id=conversation_id,
                        span_collector=span_collector,
                        language=language,
                    )
                subspan["span_name"] = "classify.parse_and_sanitize"
                subspan["status"] = "ok"
            t_parse = time.perf_counter()
            t_store = time.perf_counter()
            logger.debug(
                "classify timing: agents=%.1fms cache=%.1fms prompt=%.1fms turns=%.1fms llm=%.1fms parse=%.1fms store=%.1fms total=%.1fms",
                (t_agents - t_start) * 1000,
                (t_cache - t_agents) * 1000,
                (t_prompt - t_cache) * 1000,
                (t_turns - t_prompt) * 1000,
                (t_llm - t_turns) * 1000,
                (t_parse - t_llm) * 1000,
                (t_store - t_parse) * 1000,
                (t_store - t_start) * 1000,
            )
            return classifications, False
        except _RecoverableClassificationError:
            raise
        except (
            ValueError,
            json.JSONDecodeError,
            LLMError,
            litellm.exceptions.APIError,
            litellm.exceptions.AuthenticationError,
        ) as exc:
            logger.error(
                "Intent classification failed (%s), falling back to %s",
                type(exc).__name__,
                FALLBACK_AGENT,
                exc_info=True,
            )
            return [(FALLBACK_AGENT, user_text, 0.0)], False
        except Exception:
            logger.exception("Intent classification failed, falling back to %s", FALLBACK_AGENT)
            return [(FALLBACK_AGENT, user_text, 0.0)], False

    async def _resolve_pending_agent(self, conversation_id: str | None) -> str | None:
        """Agent that asked the pending clarifying question, when it can be pinned."""
        if self._get_pending_agent is None:
            return None
        agent_id = self._get_pending_agent(conversation_id)
        if not agent_id or agent_id in _UNPINNABLE_AGENTS or agent_id in INTERNAL_ONLY_AGENTS:
            return None
        if agent_id not in await self._get_known_agents():
            # Comma-joined multi-agent tags and unregistered agents are not
            # routable: the turn classifies normally (with the follow-up hint).
            return None
        return agent_id

    async def _pin_pending_answer(
        self, response: str, user_text: str, pending_agent: str
    ) -> list[tuple[str, str, float | None]] | None:
        """Pin the turn to ``pending_agent`` when the classifier marked an answer.

        The classifier decides (one LLM call, no keyword lists) whether the
        message answers the pending question by prefixing the line with
        :data:`ANSWER_MARKER`. The merged condensed task of that line is
        kept; the agent id is forced to the asking agent. Returns ``None``
        when no line carries the marker (normal classification applies).
        """
        marked_line = next(
            (line.strip() for line in response.split("\n") if line.strip().startswith(ANSWER_MARKER)),
            None,
        )
        if marked_line is None:
            return None
        parsed = await self.parse_classification(marked_line, user_text)
        _agent, condensed, confidence = parsed[0]
        logger.info("Follow-up answer pinned to %s: %s", pending_agent, condensed[:80])
        return [(pending_agent, condensed or user_text, confidence)]

    async def parse_classification(self, response: str, original_text: str) -> list[tuple[str, str, float | None]]:
        """Parse LLM classification response (single or multi-line).

        Expected format per line: "<agent-id> (<confidence>%): <condensed task>"
        Falls back to old format: "<agent-id>: <condensed task>"
        Falls back to general-agent if parsing fails.

        Legacy ``@entities:`` lines (verbatim_terms, retired in
        ENTITY_RES_FOLLOWUP Phase A) are no longer parsed: they fall
        through to the unknown-agent skip below and are ignored.

        P1-4: lines without an explicit ``(<nn>%)`` confidence yield
        ``None`` so downstream gating can distinguish "the model told us
        85%" from "the model did not tell us anything and we guessed".
        The previous 0.8 default poisoned the routing cache with
        synthetic confidence that was then exposed in traces as if the
        LLM had produced it.

        Returns a list of ``(agent_id, condensed_task, confidence)``
        tuples; ``confidence`` is ``None`` when the model did not supply
        one.
        """
        response = response.strip()
        known_agents = await self._get_known_agents()
        results: list[tuple[str, str, float | None]] = []

        if known_agents:
            agent_alt = "|".join(re.escape(a) for a in sorted(known_agents, key=len, reverse=True))
            fragment_re: re.Pattern[str] | None = re.compile(
                rf"\b({agent_alt})\b\s*(?:\(\s*\d+\s*%?\s*\))?\s*:\s*",
                re.IGNORECASE,
            )
        else:
            fragment_re = None

        lines = [line.strip() for line in response.split("\n") if line.strip()]
        for line in lines:
            line = line.lstrip()
            line = line.removeprefix(ANSWER_MARKER).strip()
            line = line.removeprefix("[SEQ]").strip()
            confidence: float | None
            match = _CLASSIFICATION_LINE_RE.match(line)
            if match:
                agent_id = match.group(1).strip().lower()
                confidence = min(float(match.group(2)) / 100.0, 1.0)
                condensed = match.group(3).strip()
                condensed = _sanitize_condensed(condensed, fragment_re, line)
            else:
                if ":" not in line:
                    logger.warning("Could not parse classification line: %s", line[:100])
                    continue
                agent_id, _, condensed = line.partition(":")
                agent_id = agent_id.strip().lower()
                condensed = condensed.strip()
                condensed = _sanitize_condensed(condensed, fragment_re, line)
                confidence = None
                suffix_match = _AGENT_CONFIDENCE_SUFFIX_RE.match(agent_id)
                if suffix_match:
                    # Never map "<agent> (<nn>%)" to an unknown agent id.
                    agent_id = suffix_match.group(1)
                    confidence = min(float(suffix_match.group(2)) / 100.0, 1.0)

            if agent_id not in known_agents:
                logger.warning("Unknown agent '%s' in classification, skipping line", agent_id)
                continue

            if not condensed:
                condensed = original_text

            results.append((agent_id, condensed, confidence))

        if not results:
            return [(FALLBACK_AGENT, original_text, 0.0)]

        seen: dict[str, tuple[str, float | None, list[str]]] = {}
        for agent_id, condensed, confidence in results:
            if agent_id in seen:
                existing_condensed, existing_conf, tasks = seen[agent_id]
                existing_cmp = existing_conf if existing_conf is not None else -1.0
                current_cmp = confidence if confidence is not None else -1.0
                if current_cmp > existing_cmp:
                    tasks.append(existing_condensed)
                    seen[agent_id] = (condensed, confidence, tasks)
                else:
                    tasks.append(condensed)
                    seen[agent_id] = (existing_condensed, existing_conf, tasks)
            else:
                seen[agent_id] = (condensed, confidence, [])

        deduped: list[tuple[str, str, float | None]] = []
        for agent_id, (condensed, confidence, extra_tasks) in seen.items():
            if extra_tasks:
                condensed = condensed + " ; " + " ; ".join(extra_tasks)
            deduped.append((agent_id, condensed, confidence))

        # No truncation here: per-agent deduplication already bounds the list
        # by the number of registered agents, and the multi-agent dispatch
        # enforces its fan-out cap explicitly (intents over the cap are
        # reported to the user, never dropped silently).
        deduped.sort(key=lambda x: x[2] if x[2] is not None else -1.0, reverse=True)
        return deduped

    async def repair_send_agent_classifications(
        self,
        user_text: str,
        *,
        conversation_id: str | None,
        span_collector=None,
        language: str = "en",
    ) -> list[tuple[str, str, float | None]]:
        if self._load_prompt_async is None or self._call_llm is None:
            raise _RecoverableClassificationError(_NO_CONTENT_MESSAGE)

        system_prompt_template = await self._load_prompt_async("orchestrator")
        agent_descriptions = await self.build_agent_descriptions()
        agent_examples = await self._load_agent_examples(self._load_prompt_async, language)
        lang = (language or "").strip().lower()
        if lang and lang != "en":
            language_hint = (
                f"User language hint: the user message is in '{lang}'. Write the condensed task in '{lang}'."
            )
        else:
            language_hint = ""
        system_prompt = (
            system_prompt_template.replace("{agent_descriptions}", agent_descriptions)
            .replace("{language_hint}", language_hint)
            .replace("{agent_examples}", agent_examples)
        )
        system_prompt += (
            "\n\nHard routing rules:\n"
            "- send-agent is a delivery-only second step and is NEVER valid on its own.\n"
            "- If delivery is requested, return exactly one non-send content agent first and send-agent second.\n"
            "- Never return orchestrator, filler-agent, or rewrite-agent."
        )
        messages = [{"role": "system", "content": system_prompt}]
        turns = []
        if self._get_turns is not None:
            turns = await self._get_turns(conversation_id)
        if turns:
            self._append_conversation_turn_messages(messages, turns, max_content_length=300)
        messages.append(
            {
                "role": "user",
                "content": (
                    "Repair the routing result for this request. "
                    "If the user wants content delivered somewhere, return content-agent first and send-agent second.\n\n"
                    f"Request:\n{self._wrap_user_input(user_text)}"
                ),
            }
        )
        async with _optional_span(span_collector, "llm_call", agent_id="orchestrator") as llm_span:
            response = await self._call_llm(messages, span_collector=span_collector)
            llm_span["metadata"]["model"] = "orchestrator_repair"
            llm_span["metadata"]["routing_cached"] = False
        return await self.parse_classification(response, user_text)

    async def sanitize_or_repair_classifications(
        self,
        classifications: list[tuple[str, str, float | None]],
        *,
        user_text: str,
        conversation_id: str | None,
        span_collector=None,
        language: str = "en",
        allow_repair: bool = True,
        require_send_partner: bool = False,
    ) -> tuple[list[tuple[str, str, float | None]], bool]:
        """Sanitize classifications and optionally repair invalid send-agent routing.

        Returns ``(classifications, was_repaired)`` where ``was_repaired`` is
        ``True`` when the repair LLM was invoked.
        """
        filtered = [c for c in classifications if c[0] not in INTERNAL_ONLY_AGENTS]
        if not filtered:
            raise _RecoverableClassificationError(_NO_AGENT_MESSAGE)
        if len(filtered) > 1:
            # noise is only meaningful as the sole classification -- a real
            # intent alongside it wins, so drop noise from mixed lists.
            non_noise = [c for c in filtered if c[0] != NOISE_AGENT]
            filtered = non_noise or filtered[:1]
        if len(filtered) > 1:
            # A dismissal in the same utterance as actions ("turn on the
            # light, no, forget it") is a retraction: the conservative choice
            # is to execute nothing and only acknowledge the cancel. The
            # classifier prompt asks for a lone cancel line in that case;
            # this guards against mixed outputs.
            cancel_entries = [c for c in filtered if c[0] == CANCEL_INTERACTION_AGENT]
            if cancel_entries:
                logger.info(
                    "Cancel-interaction mixed with %d other intent(s); cancel wins, actions dropped",
                    len(filtered) - len(cancel_entries),
                )
                return cancel_entries[:1], False

        send_entries = [c for c in filtered if c[0] == "send-agent"]
        content_entries = [c for c in filtered if c[0] != "send-agent"]

        if not send_entries:
            if require_send_partner:
                raise _RecoverableClassificationError(_NO_CONTENT_MESSAGE)
            return filtered, False

        if content_entries:
            return content_entries + send_entries, False

        if allow_repair:
            repaired = await self.repair_send_agent_classifications(
                user_text,
                conversation_id=conversation_id,
                span_collector=span_collector,
                language=language,
            )
            re_sanitized, _ = await self.sanitize_or_repair_classifications(
                repaired,
                user_text=user_text,
                conversation_id=conversation_id,
                span_collector=span_collector,
                language=language,
                allow_repair=False,
                require_send_partner=True,
            )
            return re_sanitized, True

        raise _RecoverableClassificationError(_NO_CONTENT_MESSAGE)
