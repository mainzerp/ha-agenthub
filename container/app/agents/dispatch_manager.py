"""Dispatch manager extracted from OrchestratorAgent.

Handles single-agent dispatch, fallback dispatch, and response
normalization.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from app.a2a._request import build_send_request
from app.a2a.protocol import JsonRpcRequest
from app.agents.agent_registry import CachedAgentRegistry
from app.agents.cancel_speech import generate_cancel_speech
from app.analytics.collector import track_agent_timeout, track_request, track_request_background
from app.analytics.tracer import _optional_span
from app.db.repository import SettingsRepository
from app.ha_client.action_marker import HaActionMarker, track_ha_actions
from app.ha_client.home_context import populate_task_context_home_context
from app.models.agent import (
    CANCEL_INTERACTION_AGENT,
    FALLBACK_AGENT,
    NOISE_AGENT,
    DispatchTask,
    TaskContext,
)

logger = logging.getLogger(__name__)

# English system lines. Callers localize them into the turn language through
# the mediation LLM (``MediationService.localize_message``); the English text
# is the fallback when that LLM call fails.
_CANNED_TIMEOUT_SPEECH = "I couldn't process that request in time."
_CANNED_GENERAL_ERROR_SPEECH = "I couldn't process that request right now."
_CANNED_ACTION_UNCONFIRMED_SPEECH = "I sent the command, but I could not confirm that it completed."

# Structured error codes of canned results (``result["error"]["code"]``).
CANNED_CODE_TIMEOUT = "timeout"
CANNED_CODE_AGENT_ERROR = "agent_error"
CANNED_CODE_ACTION_UNCONFIRMED = "action_unconfirmed"
# Canned outcomes where no agent consumed the turn: an open clarifying
# question stays pending so the user can answer again.
RETRYABLE_CANNED_CODES = frozenset({CANNED_CODE_TIMEOUT, CANNED_CODE_AGENT_ERROR})


def canned_result(speech: str, code: str) -> dict[str, Any]:
    """Result dict for an orchestrator-generated (canned) failure line.

    ``error.canned`` is the structured flag downstream code uses instead of
    comparing the speech against English literals.
    """
    return {"speech": speech, "error": {"code": code, "recoverable": True, "canned": True}}


def canned_error_code(error: Any) -> str | None:
    """Return the code of a canned error dict, else ``None``."""
    if isinstance(error, dict) and error.get("canned"):
        return str(error.get("code") or CANNED_CODE_AGENT_ERROR)
    return None


class DispatchManager:
    """Manages single-agent dispatch and the fallback dispatch."""

    def __init__(
        self,
        dispatcher,
        agent_registry: CachedAgentRegistry | None = None,
        ha_client=None,
        resolve_dispatch_timeout: Callable[[str], Awaitable[float]] | None = None,
        settings_repo=None,
    ) -> None:
        self._dispatcher = dispatcher
        self._agent_registry = agent_registry
        self._ha_client = ha_client
        self._resolve_dispatch_timeout_fn = resolve_dispatch_timeout
        self._settings_repo = settings_repo

    async def resolve_dispatch_timeout(self, agent_id: str, default_timeout: int = 5) -> float:
        if self._resolve_dispatch_timeout_fn is not None:
            return await self._resolve_dispatch_timeout_fn(agent_id)
        if self._agent_registry is not None:
            return await self._agent_registry.resolve_dispatch_timeout(
                agent_id,
                default_timeout=default_timeout,
                settings_repo=self._settings_repo or SettingsRepository,
            )
        return float(default_timeout)

    @staticmethod
    def normalize_agent_result(result_data: Any, agent_id: str | None = None) -> dict[str, Any]:
        """Coerce an agent result into a dict, logging warnings on unexpected types."""
        if isinstance(result_data, dict):
            return result_data
        if hasattr(result_data, "model_dump"):
            return result_data.model_dump(exclude_none=True)
        if isinstance(result_data, str):
            logger.warning(
                "Agent %s returned string result instead of dict; wrapping as speech",
                agent_id or "unknown",
            )
            return {"speech": result_data}
        if result_data is not None:
            logger.warning(
                "Agent %s returned unexpected result type %s; coercing to empty dict",
                agent_id or "unknown",
                type(result_data).__name__,
            )
        return {}

    async def dispatch_fallback(
        self,
        request: JsonRpcRequest,
        target_agent: str,
        span_collector,
        reason: str,
    ) -> tuple[str, Any] | None:
        """Attempt dispatch to the fallback agent.

        Returns ``(new_agent_id, response)`` on success, or ``None`` when
        the original target is already the fallback agent or the fallback
        itself timed out.
        """
        if target_agent == FALLBACK_AGENT:
            return None

        if request.params is None:
            request.params = {}
        request.params["agent_id"] = FALLBACK_AGENT
        try:
            t_fb = time.perf_counter()
            fb_timeout = await self.resolve_dispatch_timeout(FALLBACK_AGENT)
            async with _optional_span(span_collector, "dispatch_fallback", agent_id=FALLBACK_AGENT) as fb_span:
                response = await asyncio.wait_for(
                    self._dispatcher.dispatch(request),
                    timeout=fb_timeout,
                )
                fb_latency_ms = (time.perf_counter() - t_fb) * 1000
                fb_span["metadata"]["latency_ms"] = round(fb_latency_ms, 1)
                fb_span["metadata"]["from_agent"] = target_agent
                fb_span["metadata"]["reason"] = reason
                fb_span["metadata"]["dispatch_timeout_sec"] = fb_timeout
                fb_result_data = self.normalize_agent_result(response, agent_id=FALLBACK_AGENT)
                fb_span["metadata"]["agent_response"] = fb_result_data.get("speech") or ""
            await track_request(FALLBACK_AGENT, cache_hit=False, latency_ms=fb_latency_ms)
            return FALLBACK_AGENT, response
        except TimeoutError:
            await track_agent_timeout(FALLBACK_AGENT, int(fb_timeout))
            return None
        except RuntimeError:
            return None

    async def dispatch_single(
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
        """Dispatch a single task to one agent and return (agent_id, speech, result_dict)."""
        t_dispatch = time.perf_counter()
        context = TaskContext(conversation_turns=turns)
        if incoming_context:
            context.device_id = incoming_context.device_id
            context.area_id = incoming_context.area_id
            context.device_name = incoming_context.device_name
            context.area_name = incoming_context.area_name
            context.user_id = incoming_context.user_id
            # Session memory: matches resolved by the prelude overlap task.
            context.memory_context = incoming_context.memory_context
            context.source = incoming_context.source
            context.conversation_resumable = incoming_context.conversation_resumable
            context.language = incoming_context.language
            context.injection_detected = incoming_context.injection_detected
            # M-16: preserve the sequential-send marker across the context
            # rebuild so dispatched agents see the same flag.
            context.sequential_send = incoming_context.sequential_send
            # Follow-up signal: pending-question state attached by the prelude.
            context.pending_question = incoming_context.pending_question
            context.is_followup = incoming_context.is_followup
            context.topic_continuation = incoming_context.topic_continuation
            # Speaker identification: prompt context only, never auth.
            context.speaker = incoming_context.speaker
            # Requesting person (HA user -> person.*): wording only.
            context.requester_person = incoming_context.requester_person
            context.requester_name = incoming_context.requester_name
            # Phase 6: carry anaphora recency hints onto the dispatch envelope.
            context.last_entities = list(incoming_context.last_entities)
            # AI task: vision pre-step image description (untrusted context).
            context.attachment_description = incoming_context.attachment_description
        if resolved_language:
            context.language = resolved_language

        if target_agent == CANCEL_INTERACTION_AGENT:
            async with _optional_span(span_collector, "dispatch", agent_id=CANCEL_INTERACTION_AGENT) as span:
                speech = await generate_cancel_speech(context.language, user_text)
                latency_ms = (time.perf_counter() - t_dispatch) * 1000
                span["metadata"]["latency_ms"] = latency_ms
                await track_request(
                    CANCEL_INTERACTION_AGENT,
                    cache_hit=False,
                    latency_ms=latency_ms,
                )
                return CANCEL_INTERACTION_AGENT, speech, {"speech": speech, "action_executed": None}

        if target_agent == NOISE_AGENT:
            # Defensive guard: the orchestrator short-circuits sole-noise
            # turns before dispatch, but a noise entry that slips through
            # any other path must stay silent and action-free.
            async with _optional_span(span_collector, "dispatch", agent_id=NOISE_AGENT) as span:
                span["metadata"]["latency_ms"] = 0.0
                return NOISE_AGENT, "", {"speech": "", "action_executed": None}

        if self._ha_client:
            await populate_task_context_home_context(context, self._ha_client)

        agent_task = DispatchTask(
            description=condensed_task,
            conversation_id=conversation_id,
            context=context,
        )
        request = build_send_request(
            target_agent,
            agent_task,
            request_id=conversation_id or "orchestrator-dispatch",
            span_collector=span_collector,
        )
        ha_marker = HaActionMarker()
        try:
            t0 = time.perf_counter()
            noop_span: dict[str, Any] = {"metadata": {}}
            dispatch_ctx = (
                contextlib.nullcontext(noop_span)
                if skip_dispatch_span
                else _optional_span(span_collector, "dispatch", agent_id=target_agent)
            )
            dispatch_timeout = await self.resolve_dispatch_timeout(target_agent)
            async with dispatch_ctx as span:
                _t_dispatch_pre = time.perf_counter()
                with track_ha_actions(ha_marker):
                    response = await asyncio.wait_for(
                        self._dispatcher.dispatch(request),
                        timeout=dispatch_timeout,
                    )
                _t_dispatch_post = time.perf_counter()
                latency_ms = (time.perf_counter() - t0) * 1000
                span["metadata"]["latency_ms"] = round(latency_ms, 1)
                span["metadata"]["dispatch_timeout_sec"] = dispatch_timeout
                if context.memory_context:
                    span["metadata"]["memory_matches"] = len(context.memory_context)
                result_data = self.normalize_agent_result(response, agent_id=target_agent)
                _t_norm = time.perf_counter()
                logger.info(
                    "dispatch_manager agent=%s dispatch_inner=%.1fms normalize=%.1fms total=%.1fms",
                    target_agent,
                    (_t_dispatch_post - _t_dispatch_pre) * 1000,
                    (_t_norm - _t_dispatch_post) * 1000,
                    (_t_norm - _t_dispatch_pre) * 1000,
                )
                span["metadata"]["agent_response"] = result_data.get("speech") or ""
                span["metadata"]["condensed_task"] = condensed_task
            logger.debug("Agent %s responded in %.1fms", target_agent, latency_ms)
            track_request_background(target_agent, cache_hit=False, latency_ms=latency_ms)
        except TimeoutError:
            logger.warning(
                "Agent %s timed out after %.1fs, falling back",
                target_agent,
                dispatch_timeout,
            )
            await track_agent_timeout(target_agent, int(dispatch_timeout))
            if ha_marker.started:
                return self._action_unconfirmed(target_agent, "timeout")
            fb_result = await self.dispatch_fallback(request, target_agent, span_collector, "timeout")
            if fb_result is not None:
                target_agent, response = fb_result
            else:
                return (
                    target_agent,
                    _CANNED_TIMEOUT_SPEECH,
                    canned_result(_CANNED_TIMEOUT_SPEECH, CANNED_CODE_TIMEOUT),
                )
        except RuntimeError as exc:
            if ha_marker.started:
                logger.warning("Agent %s error after its HA action started: %s", target_agent, exc)
                return self._action_unconfirmed(target_agent, "agent_error")
            logger.warning(
                "Agent %s error: %s -- falling back to %s",
                target_agent,
                str(exc),
                FALLBACK_AGENT,
            )
            fb_result = await self.dispatch_fallback(request, target_agent, span_collector, "agent_error")
            if fb_result is not None:
                target_agent, response = fb_result
            else:
                return (
                    target_agent,
                    _CANNED_GENERAL_ERROR_SPEECH,
                    canned_result(_CANNED_GENERAL_ERROR_SPEECH, CANNED_CODE_AGENT_ERROR),
                )

        result = self.normalize_agent_result(response, agent_id=target_agent)
        speech = result.get("speech", "")

        error = result.get("error")
        if error:
            error_code = error.get("code", "unknown")
            logger.info(
                "Agent %s returned error: %s (recoverable=%s)",
                target_agent,
                error_code,
                error.get("recoverable", True),
            )

        return target_agent, speech, result

    @staticmethod
    def _action_unconfirmed(target_agent: str, reason: str) -> tuple[str, str, dict[str, Any]]:
        """No fallback re-dispatch once the agent's HA action went out.

        Re-sending the task to the fallback agent could execute the action a
        second time; the turn reports "sent, not confirmed" instead.
        """
        logger.warning(
            "Agent %s failed (%s) after an HA action started; skipping fallback re-dispatch",
            target_agent,
            reason,
        )
        return (
            target_agent,
            _CANNED_ACTION_UNCONFIRMED_SPEECH,
            canned_result(_CANNED_ACTION_UNCONFIRMED_SPEECH, CANNED_CODE_ACTION_UNCONFIRMED),
        )
