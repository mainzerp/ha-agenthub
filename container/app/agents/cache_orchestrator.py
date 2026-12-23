"""Cache orchestration module extracted from OrchestratorAgent.

Handles action-cache replay, routing-cache skip, cache storage
after dispatch, and cached action execution.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from app.agents.conversation_manager import extract_resolved_entities
from app.agents.personalization import personalization_user_id, speaker_profile_id
from app.agents.preferences import PREFERENCE_KINDS, current_preferences, requires_live_resolution
from app.analytics.collector import track_cache_event_background, track_request_background
from app.analytics.tracer import _optional_span
from app.cache.cache_manager import ActionReplayOutcome, ActionReplayRejected, CacheManager, RoutingSkipOutcome
from app.db.repository import SettingsRepository
from app.entity.tokens import fold_text, text_names_any
from app.entity.visibility import _index_has_async_get_by_id, entity_is_visible
from app.models.agent import (
    CANCEL_INTERACTION_AGENT,
    FALLBACK_AGENT,
    INTERNAL_ONLY_AGENTS,
    NOISE_AGENT,
    IngressTask,
    source_is_stateless_task,
)
from app.models.cache import ActionCacheEntry, CachedAction
from app.security.sensitive_actions import SensitiveActionBlocked

logger = logging.getLogger(__name__)


async def agent_is_known(agent_id: str, agent_registry=None) -> bool:
    """True when ``agent_id`` is set and (with a registry) still registered/enabled.

    Shared gate for routing-cache hits and action-cache replays: a cached
    decision must never dispatch to, or replay on behalf of, an agent that is
    no longer available.
    """
    if not agent_id:
        return False
    if agent_registry is None:
        return True
    known_agents = await agent_registry.get_known_agents()
    return agent_id in known_agents


async def routing_hit_is_still_valid(
    agent_id: str,
    entity_ids: list[str] | None,
    *,
    agent_registry=None,
    entity_index=None,
) -> bool:
    """Validate a routing-cache hit before it may skip classification.

    The cached target agent must still be registered and every entity
    referenced by the cached routing decision must still be visible to
    that agent. Fail-closed on any error.
    """
    if not await agent_is_known(agent_id, agent_registry):
        return False
    if isinstance(entity_ids, list) and entity_ids:
        if entity_index is None:
            return False
        try:
            visibility = await asyncio.gather(
                *[
                    entity_is_visible(
                        agent_id,
                        entity_id,
                        entity_index,
                        fail_closed_on_metadata_gap=True,
                    )
                    for entity_id in entity_ids
                ]
            )
        except Exception:
            logger.debug(
                "Routing-cache visibility check failed for agent=%s entities=%s",
                agent_id,
                entity_ids,
                exc_info=True,
            )
            return False
        if not all(visibility):
            return False
    return True


# ``cache_lookup`` span ``hit_type`` for a turn whose cache lookup did not run;
# ``skip_reason`` on the same span says why (see ``record_cache_lookup_skipped``).
CACHE_LOOKUP_SKIPPED = "skipped"


async def record_cache_lookup_skipped(span_collector, reason: str) -> None:
    """Record a ``cache_lookup`` span for a turn that skipped the cache lookup.

    Keeps ``trace_summary.cache_hit_type`` explicit (``skipped``) instead of
    null. Reasons: ``pending_question``, ``pre_classified``,
    ``stateless_task``, ``compound_utterance``, ``cache_disabled``,
    ``cache_unavailable``. Trace only -- no analytics cache event is emitted.
    """
    async with _optional_span(span_collector, "cache_lookup", agent_id="orchestrator") as cache_span:
        cache_span["metadata"]["hit_type"] = CACHE_LOOKUP_SKIPPED
        cache_span["metadata"]["skip_reason"] = reason
        cache_span["metadata"]["cache_tier"] = 0


def _has_speaker(context: Any) -> bool:
    """True when the turn carries a voice-identified speaker (``TaskContext.speaker``)."""
    return context is not None and getattr(context, "speaker", None) is not None


def _str_attr(obj: Any, name: str) -> str:
    """``obj.name`` when it is a non-empty string, else ``""``."""
    value = getattr(obj, name, None) if obj is not None else None
    return value.strip() if isinstance(value, str) else ""


_CACHED_SERVICE_DATA_KEYS: frozenset[str] = frozenset(
    {
        "brightness",
        "brightness_pct",
        "color_name",
        "color_temp",
        "color_temp_kelvin",
        "rgb_color",
        "hs_color",
        "xy_color",
        "transition",
        "effect",
        "volume_level",
        "source",
        "media_content_id",
        "media_content_type",
        "temperature",
        "hvac_mode",
        "preset_mode",
        "fan_mode",
        "swing_mode",
        "position",
        "percentage",
    }
)


class CacheOrchestrator:
    """Manages cache replay, storage, and cached action execution."""

    def __init__(
        self,
        cache_manager: CacheManager | None = None,
        entity_index=None,
        ha_client=None,
        agent_registry=None,
        calendar_injector=None,
        get_turns: Callable[[str | None], Awaitable[list[dict[str, Any]]]] | None = None,
        store_turn: Callable[..., Awaitable[None]] | None = None,
        merge_voice_followup_and_organic: Callable[..., Awaitable[tuple[str, bool]]] | None = None,
        create_trace: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        self._cache_manager = cache_manager
        self._entity_index = entity_index
        self._ha_client = ha_client
        self._agent_registry = agent_registry
        self._calendar_injector = calendar_injector
        self._get_turns = get_turns
        self._store_turn = store_turn
        self._merge_voice_followup_and_organic = merge_voice_followup_and_organic
        self._create_trace = create_trace

    @property
    def cache_manager(self) -> CacheManager | None:
        return self._cache_manager

    @staticmethod
    def bool_setting_default(default: bool) -> str:
        return "true" if default else "false"

    async def _get_bool_setting_impl(self, key: str, default: bool) -> bool:
        try:
            legacy_key = {
                "cache.compound_utterance_bypass": "routing.compound_utterance_bypass",
            }.get(key)
            raw = await SettingsRepository.get_value(key, None)
            if raw is None and legacy_key is not None:
                raw = await SettingsRepository.get_value(legacy_key, None)
        except Exception:
            logger.debug("Failed to read setting %s, using default %s", key, default, exc_info=True)
            return default
        if raw is None:
            return default
        normalized = str(raw).strip().lower()
        if not normalized:
            return default
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
        return default

    @staticmethod
    def is_actionable_routing_agent(target_agent: str) -> bool:
        return (
            target_agent not in (FALLBACK_AGENT, CANCEL_INTERACTION_AGENT, NOISE_AGENT, "send-agent")
            and target_agent not in INTERNAL_ONLY_AGENTS
        )

    @staticmethod
    def _is_readonly_action_result(action_executed) -> bool:
        if not isinstance(action_executed, dict):
            return False
        action_name = str(action_executed.get("action") or "").strip().lower()
        if not action_name:
            service_name = str(action_executed.get("service") or "").strip().lower()
            action_name = service_name.split("/", 1)[1] if "/" in service_name else service_name
        return action_name.startswith(("query_", "list_"))

    @staticmethod
    def build_synthetic_classifications(
        routing: RoutingSkipOutcome,
    ) -> list[tuple[str, str, float | None]]:
        return [(routing.agent_id, routing.condensed_task, 1.0)]

    async def try_cache_replay(
        self,
        *,
        task: IngressTask | None = None,
        user_text: str,
        language: str = "en",
        requesting_agent_id: str = "orchestrator",
        span_collector=None,
        check_visibility: Callable[[str, str], Awaitable[bool]] | None = None,
        exec_cached_action: Callable[..., Awaitable[dict[str, Any] | None]] | None = None,
    ) -> tuple[ActionReplayOutcome | None, RoutingSkipOutcome | None]:
        """Try action replay first, then routing skip, before live classify."""
        if not self._cache_manager:
            await record_cache_lookup_skipped(span_collector, "cache_unavailable")
            return None, None
        if not await self._get_bool_setting_impl("cache.enabled", True):
            await record_cache_lookup_skipped(span_collector, "cache_disabled")
            return None, None

        _check_vis = check_visibility or self.cached_action_is_still_visible
        device_id = task.context.device_id if task and task.context else None

        async def _exec_action(cached_action: CachedAction) -> dict[str, Any] | None:
            # Action rows have no device binding. Resolve players live on Assist
            # satellites, including while the device registry is warming up.
            if device_id and cached_action.entity_id.startswith("media_player."):
                lookup = getattr(self._ha_client, "cached_entities_for_device", None)
                linked = lookup(device_id) if lookup else None
                if linked is None or any(eid.startswith("assist_satellite.") for eid in linked):
                    return None
            return await (exec_cached_action or self.execute_cached_action)(cached_action)

        async with _optional_span(span_collector, "cache_lookup", agent_id="orchestrator") as cache_span:
            action_hit = await self._cache_manager.try_replay_action(
                query_text=user_text,
                language=language,
                requesting_agent_id=requesting_agent_id,
                origin_area_id=(task.context.area_id if task and task.context else None),
                origin_device_id=device_id,
                check_visibility=_check_vis,
                execute_cached_action=_exec_action,
                span_collector=span_collector,
                check_agent=self._cached_agent_is_known,
                requires_live_resolution=requires_live_resolution,
            )
            # Action-tier outcome is recorded on the span even when the
            # final hit_type comes from the routing tier ("miss" = no row).
            if isinstance(action_hit, ActionReplayRejected):
                action_tier_reason = action_hit.reason
                cache_span["metadata"].update(action_hit.details)
            else:
                action_tier_reason = "miss" if action_hit is None else "action_hit"
            cache_span["metadata"]["action_tier_reason"] = action_tier_reason
            if isinstance(action_hit, ActionReplayRejected):
                if not action_hit.allow_routing_skip:
                    cache_span["metadata"]["hit_type"] = action_hit.reason
                    cache_span["metadata"]["cache_tier"] = 0
                    # Origin/provenance rejection is not an ordinary cache
                    # miss: routing skip would bypass the live resolution
                    # required to select the current area target.
                    return None, None
                # visibility_rejected / visibility_deferred_index_not_ready /
                # replay_failed keep the fall-through
                # to the routing tier (its own visibility gate still runs).
            elif action_hit is not None:
                cache_span["metadata"]["hit_type"] = "action_hit"
                cache_span["metadata"]["similarity"] = action_hit.similarity
                cache_span["metadata"]["cached_agent_id"] = action_hit.agent_id
                cache_span["metadata"]["cache_tier"] = 3
                return action_hit, None

            routing_hit = await self._cache_manager.try_routing_skip(
                query_text=user_text,
                language=language,
            )
            if routing_hit is not None:
                # kind is "routing_hit" (exact) or "semantic_hit" (P4 tier);
                # BOTH flow through the identical fail-closed validation
                # (agent registered + per-entity visibility recheck,
                # Directives 2 and 7) before classification may be skipped.
                is_semantic = routing_hit.kind == "semantic_hit"
                if routing_hit.lookup_ms is not None:
                    cache_span["metadata"]["routing_lookup_ms"] = round(routing_hit.lookup_ms, 1)
                if not await self._routing_hit_is_still_valid(routing_hit):
                    # The served row itself (the neighbour for a semantic
                    # hit) names an unavailable agent or invisible entity:
                    # that row is invalid for every wording, so delete it.
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            self._cache_manager.invalidate_routing,
                            routing_hit.source_entry_id or routing_hit.entry_id,
                        )
                    cache_span["metadata"]["hit_type"] = "semantic_invalid" if is_semantic else "routing_invalid"
                    cache_span["metadata"]["cached_agent_id"] = routing_hit.agent_id
                    cache_span["metadata"]["cache_tier"] = 0
                    return None, None
                # A similar device command cannot distinguish a first save from a
                # one-time action. Keep exact routing and unrelated domains fast.
                preferences = current_preferences()
                if (
                    is_semantic
                    and preferences
                    and preferences.owner
                    and (routing_hit.agent_id in PREFERENCE_KINDS or routing_hit.agent_id == FALLBACK_AGENT)
                ):
                    cache_span["metadata"].update(hit_type="preference_intent_check", cache_tier=0)
                    return None, None
                cache_span["metadata"]["hit_type"] = routing_hit.kind
                cache_span["metadata"]["similarity"] = routing_hit.similarity
                cache_span["metadata"]["cached_agent_id"] = routing_hit.agent_id
                # Tier 1 = routing hit served from the routing cache. (The
                # Tier-2 entity-binding tier was removed in
                # ENTITY_RESOLUTION_REWORK; agents recall entities
                # themselves.)
                cache_span["metadata"]["cache_tier"] = 1
                return None, routing_hit

            # A rejected action row stays visible as the final hit_type when
            # the routing tier has nothing either.
            cache_span["metadata"]["hit_type"] = action_tier_reason
            cache_span["metadata"]["cache_tier"] = 0
            track_cache_event_background(tier="both_miss", hit_type="miss")
            return None, None

    async def cached_action_is_still_visible(self, agent_id: str, entity_id: str) -> bool:
        """Re-evaluate per-agent visibility rules for a cached action's entity.

        Mirrors the include/exclude semantics enforced by
        ``EntityMatcher._apply_visibility_rules`` for the live path.
        Fail-closed: any error is treated as "not visible" so a cached
        action cannot fire when visibility cannot be evaluated.
        """
        if not entity_id:
            return False
        # HA answers 200 for service calls on unknown entities, so a replay
        # would "succeed" against a removed entity. Require the entity to be
        # present in the entity index (fail-closed without an index).
        if self._entity_index is None:
            return False
        try:
            if _index_has_async_get_by_id(self._entity_index):
                indexed = await self._entity_index.get_by_id_async(entity_id)
            else:
                indexed = self._entity_index.get_by_id(entity_id)
        except Exception:
            logger.debug("Entity index lookup failed for %s; treating as not visible", entity_id, exc_info=True)
            return False
        if indexed is None:
            return False
        try:
            return await entity_is_visible(
                agent_id,
                entity_id,
                self._entity_index,
                fail_closed_on_metadata_gap=True,
            )
        except Exception:
            logger.debug(
                "Visibility evaluation failed for agent=%s entity=%s; treating as not visible",
                agent_id,
                entity_id,
                exc_info=True,
            )
            return False

    async def _cached_agent_is_known(self, agent_id: str) -> bool:
        """Action-replay agent gate; same semantics as the routing tier's check."""
        return await agent_is_known(agent_id, self._agent_registry)

    async def _routing_hit_is_still_valid(self, routing_hit: RoutingSkipOutcome) -> bool:
        """Validate a routing-cache hit before it is allowed to skip classification."""
        return await routing_hit_is_still_valid(
            routing_hit.agent_id,
            getattr(routing_hit, "entity_ids", None),
            agent_registry=self._agent_registry,
            entity_index=self._entity_index,
        )

    async def finalize_action_replay_hit(
        self,
        hit: ActionReplayOutcome,
        conversation_id: str,
        user_text: str,
        span_collector,
        *,
        task: IngressTask | None = None,
    ) -> dict[str, Any]:
        """Finalize a successful action-cache full hit."""
        t0_finalize = time.perf_counter()
        target_agent = hit.agent_id or "unknown"
        task_context = getattr(task, "context", None) if task is not None else None
        raw_speech = hit.original_response_text or hit.response_text or ""
        speech = raw_speech

        reminder_text: str | None = None
        if self._calendar_injector is not None:
            try:
                async with _optional_span(span_collector, "calendar_inject", agent_id="orchestrator") as cal_span:
                    reminder_text = await self._calendar_injector.inject_reminders(
                        utterance=task.description if task else None,
                        device_id=task_context.device_id if task_context else None,
                        area_id=task_context.area_id if task_context else None,
                        user_id=personalization_user_id(task_context)[0],
                        identity_source=personalization_user_id(task_context)[1],
                        language=(task_context.language if task_context else "en") or "en",
                    )
                    cal_span["metadata"]["reminder_injected"] = bool(reminder_text)
                    cal_span["metadata"]["reminder_length"] = len(reminder_text or "")
            except Exception:
                logger.debug("Calendar reminder injection failed", exc_info=True)

        if self._cache_manager:
            async with _optional_span(span_collector, "rewrite", agent_id="rewrite-agent") as rw_span:
                speech = await self._cache_manager.apply_rewrite(hit, user_text=user_text, reminder_text=reminder_text)
                if hit.rewrite_applied or hit.rewrite_failed:
                    # Target language handed to the rewrite agent (cache entry language).
                    rw_span["metadata"]["language"] = getattr(hit, "language", None) or "en"
                if hit.rewrite_applied:
                    rw_span["metadata"]["original_text"] = hit.original_response_text or ""
                    rw_span["metadata"]["rewritten_text"] = speech
                    rw_span["metadata"]["latency_ms"] = hit.rewrite_latency_ms
                    rw_span["metadata"]["success"] = True
                elif hit.rewrite_failed:
                    # The rewrite was attempted and failed: the stored original
                    # agent speech is served and the span is marked as errored.
                    rw_span["status"] = "error"
                    rw_span["metadata"]["original_text"] = raw_speech
                    rw_span["metadata"]["latency_ms"] = hit.rewrite_latency_ms
                    rw_span["metadata"]["success"] = False
                    rw_span["metadata"]["fallback"] = "cached_response"

        if reminder_text and not hit.rewrite_applied:
            separator = " " if speech and speech[-1] in ".!?" else ". "
            speech = f"{speech}{separator}{reminder_text}" if speech else reminder_text

        async with _optional_span(span_collector, "return", agent_id="orchestrator") as ret_span:
            ret_span["metadata"]["from_agent"] = target_agent
            ret_span["metadata"]["agent_response"] = raw_speech
            ret_span["metadata"]["final_response"] = speech
            ret_span["metadata"]["mediated"] = bool(hit.rewrite_applied)
            ret_span["metadata"]["action_cache_hit"] = True
            ret_span["metadata"]["response_cache_hit"] = False
            ret_span["metadata"]["sanitized"] = False
            prior_turns = []
            if self._get_turns is not None:
                prior_turns = await self._get_turns(conversation_id)
            if self._store_turn is not None:
                # Keep anaphora hints current: "turn it off" after a replayed
                # "turn on the kitchen light" must refer to the kitchen light,
                # exactly as after a live turn.
                resolved_entities = await extract_resolved_entities(hit.replay_result, self._entity_index)
                await self._store_turn(
                    conversation_id,
                    user_text,
                    speech,
                    agent_id=target_agent,
                    resolved_entities=resolved_entities,
                    user_id=task_context.user_id if task_context else None,
                    language=task_context.language if task_context else None,
                    source=task_context.source if task_context else None,
                    memory_user_id=personalization_user_id(task_context)[0],
                    speaker_profile_id=speaker_profile_id(task_context),
                )

        vf_effective = False
        if self._merge_voice_followup_and_organic is not None:
            speech, vf_effective = self._merge_voice_followup_and_organic(
                speech,
                agent_requested=False,
                mediated_followup=False,
            )

        if span_collector and self._create_trace is not None:
            try:
                await self._create_trace(
                    span_collector,
                    conversation_id,
                    user_text,
                    speech,
                    target_agent,
                    1.0,
                    user_text,
                    [(target_agent, user_text, 1.0, [])],
                    prior_turns,
                    task_context=task_context,
                    voice_followup=vf_effective,
                )
            except Exception:
                logger.warning("action-replay _create_trace failed", exc_info=True)

        # M10: cache-hit turns were invisible in request analytics -- record
        # the finalization latency as a cache-hit request event (fire and
        # forget, hot path).
        track_request_background(
            target_agent,
            cache_hit=True,
            latency_ms=(time.perf_counter() - t0_finalize) * 1000,
        )

        return {
            "speech": speech,
            "routed_to": target_agent,
            "action_executed": hit.replay_result,
            "sanitized": True,
            "voice_followup": vf_effective,
        }

    async def store_after_dispatch(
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
        """Store either an action-cache row or a routing-cache row, never both.

        An action row stores only the unmediated agent speech
        (``original_response_text``; ``speech`` only when the caller has no
        separate agent speech): mediated speech can carry per-turn additions
        (calendar reminder, closing question) or the requesting person's
        name and is never replayed. Agents that receive the requester /
        speaker prompt line (``_receives_speaker_context``, registry lookup)
        never write an action row; their routing row (no speech) is kept.
        A turn with a voice-identified speaker writes an action row only when
        ``user_text`` names every executed entity (``_text_names_entities``),
        else only the routing row.

        Background turns (``source="background"``, e.g. wake briefings) never
        store a cache row: their synthetic prompts are not user phrasings.
        Stateless AI-task turns (``source="ai_task"``) never store one either:
        their instructions are automation prompts, not user phrasings.

        Action rows are global unless the executed entity was selected
        through the turn's origin area (see ``_origin_area_binding``).
        ``used_origin_context`` only reports that origin context was present
        and is kept for caller compatibility; it does not decide the binding.
        """
        preferences = current_preferences()
        if preferences and (preferences.manage or preferences.personalized or preferences.affects(target_agent)):
            return False, False
        if merged_multi_agent or not self._cache_manager or not speech or has_error:
            return False, False
        task_context = getattr(task, "context", None) if task is not None else None
        task_source = getattr(task_context, "source", None)
        if task_source == "background" or source_is_stateless_task(task_source):
            return False, False
        if not await self._get_bool_setting_impl("cache.enabled", True):
            return False, False
        if (
            target_agent in (CANCEL_INTERACTION_AGENT, NOISE_AGENT, "send-agent")
            or target_agent in INTERNAL_ONLY_AGENTS
        ):
            return False, False

        entity_ids: list[str] = []
        if hasattr(action_executed, "model_dump"):
            action_executed = action_executed.model_dump()
        if isinstance(action_executed, dict):
            raw_entity_ids = action_executed.get("entity_ids")
            if isinstance(raw_entity_ids, list):
                entity_ids.extend(str(item) for item in raw_entity_ids if item)
            entity_id = str(action_executed.get("entity_id") or "").strip()
            if entity_id:
                entity_ids.append(entity_id)
            entity_ids = list(dict.fromkeys(entity_ids))

        # Context-dependent turns are keyed by their exact text but resolved
        # through conversation state: a follow-up answer ("the kitchen one")
        # or an anaphoric command ("turn it off") resolved via last_entities
        # would replay against the same entity in an unrelated conversation.
        # Neither tier stores them -- a routing row for "turn it off" would
        # equally misroute when the referent is a different domain.
        if await self._is_context_dependent_turn(task, entity_ids, action_executed, user_text=user_text):
            return False, False

        confidence_value = confidence if confidence is not None else 0.0
        readonly_action = self._is_readonly_action_result(action_executed)
        if isinstance(action_executed, dict) and action_executed.get("success"):
            # Multi-action turns executed N service calls; a single
            # CachedAction cannot replay them, so they are never
            # action-cached -- like read-only turns they store a routing
            # entry only. ``multi_action`` is the explicit signal: two
            # blocks on the same entity, or a partially failed turn,
            # leave only one id in ``entity_ids``.
            multi_action = bool(action_executed.get("multi_action")) or len(entity_ids) > 1
            if readonly_action or multi_action:
                try:
                    await self._cache_manager.store_routing_async(
                        user_text,
                        target_agent,
                        confidence_value,
                        language=language,
                        entity_ids=entity_ids,
                    )
                    return False, True
                except Exception:
                    logger.warning("Failed to store routing decision", exc_info=True)
                    return False, False

            if action_executed.get("cacheable", True) is False:
                return False, False
            # No-op skip (entity already in target state): the speech is
            # state-dependent and would be wrong on replay -- store nothing.
            if action_executed.get("noop"):
                return False, False
            raw_service_data = action_executed.get("service_data") or {}
            if isinstance(raw_service_data, dict) and "condition" in raw_service_data:
                return False, False

            executed_command = action_executed.get("executed_command")
            if target_agent == "climate-agent" and not isinstance(executed_command, dict):
                # Climate write actions must carry the executor-audited HA
                # command.  Do not replace it with a second mapper or store a
                # routing row that could skip the required live execution.
                return False, False
            if isinstance(executed_command, dict):
                domain = str(executed_command.get("domain") or "").strip().lower()
                action_name = str(executed_command.get("service") or "").strip().lower()
                entity_id = str(executed_command.get("entity_id") or "").strip()
                canonical_data = executed_command.get("service_data")
                if not domain or not action_name or not entity_id or not isinstance(canonical_data, dict):
                    return False, False
                cached_service_data = dict(canonical_data)
            else:
                entity_id = str(action_executed.get("entity_id") or "").strip()
                action_name = str(action_executed.get("action") or "").strip().lower()
                domain = entity_id.split(".", 1)[0] if "." in entity_id else ""
                cached_service_data = {}
                if isinstance(raw_service_data, dict):
                    for key in _CACHED_SERVICE_DATA_KEYS:
                        if key in raw_service_data:
                            cached_service_data[key] = raw_service_data[key]
            # Agents that get the requester / speaker prompt line may name the
            # user in their own speech: no action row (the routing row below
            # holds no speech and is still written).
            action_cacheable = bool(entity_id and action_name) and not await self._receives_speaker_context(
                target_agent
            )
            # Voice-identified speaker: personal memory may have picked the
            # entity ("my light"), so the row is keyed by text alone only when
            # that text names every executed entity itself.
            if action_cacheable and _has_speaker(task_context):
                action_cacheable = await self._text_names_entities(
                    user_text, list(dict.fromkeys([entity_id, *entity_ids]))
                )
            bound_area_id: str | None = None
            if action_cacheable:
                action_cacheable, bound_area_id = await self._origin_area_binding(
                    task, list(dict.fromkeys([entity_id, *entity_ids]))
                )
            if action_cacheable:
                cached_action = CachedAction(
                    service=f"{domain}/{action_name}" if domain else action_name,
                    entity_id=entity_id,
                    service_data=cached_service_data,
                )
                entry = ActionCacheEntry(
                    query_text=user_text,
                    language=language,
                    agent_id=target_agent,
                    condensed_task=condensed_task,
                    confidence=confidence_value,
                    # Replay speech: always the unmediated agent speech (the
                    # rewrite source and the fallback when the rewrite fails).
                    response_text=original_response_text or speech,
                    original_response_text=original_response_text or speech,
                    cached_action=cached_action,
                    entity_ids=entity_ids,
                    # Global unless the target was selected through the
                    # origin area; never bound to a device (schema 6).
                    origin_area_id=bound_area_id,
                    origin_device_id=None,
                    origin_required=bound_area_id is not None,
                    executed_at=datetime.now(UTC).isoformat(),
                )
                try:
                    await self._cache_manager.store_action_async(entry)
                    return True, False
                except Exception:
                    logger.warning("Failed to store action cache entry", exc_info=True)
                    return False, False

        # R-A (ENTITY_RESOLUTION_REWORK): never cache routing decisions from
        # unverified turns -- a failed action, a turn that ended in a
        # clarifying question, or a turn where nothing was executed at all
        # (action_executed None/non-dict, e.g. general-agent answers) carries
        # no verified agent/entity binding, so serving it later would
        # misroute the same phrasing.
        if not isinstance(action_executed, dict) or not action_executed.get("success"):
            return False, False

        try:
            await self._cache_manager.store_routing_async(
                user_text,
                target_agent,
                confidence_value,
                language=language,
                entity_ids=entity_ids,
            )
            return False, True
        except Exception:
            logger.warning("Failed to store routing decision", exc_info=True)
            return False, False

    async def _origin_area_binding(
        self,
        task: IngressTask | None,
        entity_ids: list[str],
    ) -> tuple[bool, str | None]:
        """Decide the origin binding of an action row: ``(cacheable, area_id)``.

        ``(True, None)`` stores a global row, ``(True, area)`` a row bound to
        the turn's origin area, ``(False, None)`` no action row at all.

        Device-dependent media actions are marked non-cacheable before this
        check. For cacheable actions the origin area can bias selection via
        ``preferred_area_id``, keyword recall and the agent prompt.
        A target outside the origin area (or a turn
        without area context) was selected by the wording alone and the row
        is global. A target inside the origin area may have been chosen
        because of it and is bound to that area -- conservatively, even when
        the wording also names it explicitly; the next live turn from
        another area then re-learns the phrase as a global row. When the
        target's area cannot be determined the row is area-bound; when the
        turn names an area only by name (no ``area_id``) such a row cannot
        be bound and is not stored.
        """
        context = getattr(task, "context", None) if task is not None else None
        origin_area_id = _str_attr(context, "area_id") or None
        origin_area_name = fold_text(_str_attr(context, "area_name"))
        if not origin_area_id and not origin_area_name:
            return True, None
        for entity_id in entity_ids:
            entry = await self._lookup_index_entry(entity_id)
            if entry is None:
                in_origin_area = True
            else:
                entity_area = _str_attr(entry, "area") or None
                entity_area_name = fold_text(_str_attr(entry, "area_name"))
                in_origin_area = bool(
                    (origin_area_id and entity_area == origin_area_id)
                    or (origin_area_name and entity_area_name == origin_area_name)
                )
            if in_origin_area:
                return (True, origin_area_id) if origin_area_id else (False, None)
        return True, None

    async def _lookup_index_entry(self, entity_id: str):
        """Entity-index entry for ``entity_id``; None when absent or the lookup fails."""
        if self._entity_index is None or not entity_id:
            return None
        try:
            if _index_has_async_get_by_id(self._entity_index):
                return await self._entity_index.get_by_id_async(entity_id)
            return self._entity_index.get_by_id(entity_id)
        except Exception:
            logger.debug("Entity index lookup failed for %s during cache store", entity_id, exc_info=True)
            return None

    async def _receives_speaker_context(self, agent_id: str) -> bool:
        """True when the dispatched agent gets the requester prompt line (registry lookup)."""
        probe = getattr(self._agent_registry, "receives_speaker_context", None)
        if probe is None:
            return False
        try:
            return (await probe(agent_id)) is True
        except Exception:
            logger.debug("receives_speaker_context lookup failed for %s", agent_id, exc_info=True)
            return False

    async def _is_context_dependent_turn(
        self,
        task: IngressTask | None,
        entity_ids: list[str],
        action_executed,
        *,
        user_text: str = "",
    ) -> bool:
        """True when the turn's outcome depended on conversation context.

        Signals: the turn answered a pending clarifying question
        (``is_followup`` / ``pending_question``), or an
        executed entity was resolved FROM conversation context: it is one of
        the anaphora hints offered via ``last_entities`` and ``user_text``
        (the cache key) does not name it (see ``_names_referent``). A recent
        referent the user named explicitly ("Keller ausschalten" after
        "Keller einschalten") is selected by the wording alone and is stored.

        A voice-identified speaker is not a signal here: replay speech is the
        unmediated agent speech, agents that see the speaker's name write no
        action row, and the entity-naming rule for speaker turns lives in
        ``store_after_dispatch``.
        """
        context = getattr(task, "context", None) if task is not None else None
        if context is None:
            return False
        if getattr(context, "is_followup", False) or getattr(context, "pending_question", None):
            return True
        hints = {}
        for le in getattr(context, "last_entities", None) or []:
            key = str(getattr(le, "entity_id", "") or "").strip().lower()
            if key:
                hints.setdefault(key, le)
        if not hints:
            return False
        executed = {eid.strip().lower(): eid.strip() for eid in entity_ids if eid and eid.strip()}
        if isinstance(action_executed, dict):
            command = action_executed.get("executed_command")
            if isinstance(command, dict) and command.get("entity_id"):
                command_id = str(command["entity_id"]).strip()
                executed.setdefault(command_id.lower(), command_id)
        user_text = user_text or _str_attr(task, "description")
        for key, entity_id in executed.items():
            hint = hints.get(key)
            if hint is not None and not await self._names_referent(user_text, entity_id, hint):
                return True
        return False

    async def _text_names_entities(self, user_text: str, entity_ids: list[str]) -> bool:
        """True when ``user_text`` names every entity in ``entity_ids`` (see ``_names_referent``)."""
        ids = [eid for eid in entity_ids if eid]
        if not ids:
            return False
        for entity_id in ids:
            if not await self._names_referent(user_text, entity_id, None):
                return False
        return True

    async def _names_referent(self, user_text: str, entity_id: str, hint) -> bool:
        """True when ``user_text`` names the referent ``entity_id`` itself.

        Provenance check for a recent referent: the cache row is keyed by
        ``user_text`` alone, so it may only be stored when that text
        identifies the entity without the conversation. Name sources are the
        index entry's ``friendly_name``, ``aliases`` and ``device_name`` (the
        hint's ``friendly_name`` when the entry is unavailable); every token
        of one name must occur in the text (``text_names_any``). Area names
        do not count. No name source at all -> False (conservative).
        """
        entry = await self._lookup_index_entry(entity_id)
        names: list[str] = []
        if entry is not None:
            names.append(_str_attr(entry, "friendly_name"))
            names.extend(alias for alias in (getattr(entry, "aliases", None) or []) if isinstance(alias, str))
            names.append(_str_attr(entry, "device_name"))
        else:
            names.append(_str_attr(hint, "friendly_name"))
        return text_names_any(user_text, [name for name in names if name])

    async def invalidate_served_routing(
        self,
        entry_id: str,
        *,
        reason: str,
        clarifying_question: bool = False,
    ) -> None:
        """Invalidate a served routing-cache entry after the cached agent's turn failed (R-B).

        Thin wrapper over ``CacheManager.invalidate_routing``; failures are
        contained (the next identical phrasing simply re-classifies via LLM
        on the next turn either way once the entry is gone). Semantic-hit
        handles never delete the borrowed neighbour row (see
        ``CacheManager.invalidate_routing``). ``clarifying_question=True``
        marks a turn that ended in a clarifying question from the correctly
        routed agent; it is not a routing failure and is a no-op.
        """
        if not entry_id or not self._cache_manager or clarifying_question:
            return
        try:
            await asyncio.to_thread(self._cache_manager.invalidate_routing, entry_id)
        except Exception:
            logger.debug("Failed to invalidate served routing entry %s", entry_id, exc_info=True)
        else:
            logger.info("Invalidated served routing entry %s (reason=%s)", entry_id, reason)

    async def execute_cached_action(self, cached_action) -> dict[str, Any] | None:
        """Execute a cached action via HA client. Fast path: direct REST call only.

        Skips the WebSocket observer used by the live executor path.
        For idempotent actions (turn_on, turn_off, etc.) the REST call
        itself is sufficient; we do not wait for state confirmation.
        """
        if not self._ha_client or not cached_action:
            return None

        service = cached_action.service or ""
        if "/" in service:
            domain, action = service.split("/", 1)
        else:
            domain, action = service, ""
        entity_id = cached_action.entity_id or ""
        service_data = cached_action.service_data or None

        if not domain or not action or not entity_id:
            return None

        try:
            await self._ha_client.call_service(
                domain,
                action,
                entity_id,
                service_data or None,
            )
            return {
                "success": True,
                "entity_id": entity_id,
                "action": action,
                "state": None,
                "source": "cached_call",
            }
        except SensitiveActionBlocked:
            # Approval backstop: a sensitive action is never replayed from
            # the cache; the caller invalidates the entry and runs live.
            raise
        except Exception:
            logger.warning("Cached action execution failed", exc_info=True)
            return None
