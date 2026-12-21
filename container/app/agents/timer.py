"""Timer and alarm agent with direct HA REST API execution."""

from app.agents.actionable import ActionableAgent
from app.agents.decorator import agent
from app.agents.satellite_targeting import (
    resolve_satellite_target_name,
)
from app.agents.timer_executor import ENTITY_ACTIONS, ENTITY_FREE_ACTIONS, execute_timer_action
from app.models.agent import AgentCard, AgentErrorCode, DispatchTask, TaskResult


@agent(
    agent_id="timer-agent",
    name="Timer Agent",
    description="Manages timers, alarms, reminders, and scheduled actions. Start, cancel, pause, resume, snooze and silence ringing timers. Sets alarms, schedules delayed actions and sleep timers. Reports timer status and remaining time.",
    skills=[
        "timer_set",
        "timer_cancel",
        "timer_pause",
        "timer_resume",
        "timer_snooze",
        "timer_query",
        "alarm",
        "reminder",
        "delayed_action",
        "sleep_timer",
    ],
    prompt_name="timer",
    # ``allowed_domains`` drives keyword recall (the LLM candidate block).
    # ``input_datetime`` is deliberately absent: timer-agent sees those
    # helpers only so AlarmMonitor may ring labelled ones; alarms are
    # AgentHub-internal and the agent never acts on a helper, so helpers
    # must not be offered to the LLM as action candidates.
    allowed_domains=frozenset({"timer", "input_boolean"}),
    # Timer labels come from the user. Device-linked controls are resolved
    # separately from recalled entity candidates.
    entity_actions=ENTITY_ACTIONS,
    entity_free_actions=ENTITY_FREE_ACTIONS,
    db_gated=True,
)
class TimerAgent(ActionableAgent):
    """Controls timers and reminders via HA REST API."""

    _clarify_on_not_found = False
    # Timer and reminder labels may name the requesting person (HA user or
    # voice-matched speaker).
    _receives_speaker_context = True

    async def _do_execute(self, action, ha_client, entity_index, entity_matcher, *, agent_id, span_collector=None):
        # FLOW-CTX-1 (0.18.6): the current task/context is exposed via
        # ContextVar-backed accessors set by ``ActionableAgent.handle_task``
        # for every subclass.
        ctx = self._get_current_task_context()
        device_id = ctx.device_id if ctx else None
        area_id = ctx.area_id if ctx else None
        language = ctx.language if ctx else None
        timezone = ctx.timezone if ctx else None
        metadata: dict = {}

        params = action.get("parameters") or {}
        explicit_target_name = str(params.get("target_satellite") or "").strip()
        if explicit_target_name:
            resolved_target, resolution_error = await resolve_satellite_target_name(
                explicit_target_name,
                entity_index=entity_index,
                ha_client=ha_client,
                agent_id=agent_id,
            )
            if resolution_error is not None:
                return {
                    "speech": resolution_error.message,
                    "error": {
                        "code": AgentErrorCode.ENTITY_NOT_FOUND,
                        "message": resolution_error.message,
                        "recoverable": True,
                    },
                    "metadata": {
                        "satellite_targeting": {
                            "explicit_name": explicit_target_name,
                            "status": resolution_error.code,
                            "candidates": resolution_error.candidates,
                        }
                    },
                }

            if resolved_target is None or not resolved_target.device_id:
                return {
                    "success": False,
                    "speech": "Which satellite should I use? I could not identify that device.",
                    "voice_followup": True,
                    "metadata": {"status": "needs_target"},
                }
            device_id = resolved_target.device_id
            area_id = resolved_target.area_id
            metadata["satellite_targeting"] = {
                "explicit_name": explicit_target_name,
                "status": "resolved",
                "entity_id": resolved_target.entity_id,
                "device_id": device_id,
                "area_id": area_id,
                "area_name": resolved_target.area_name,
            }

        result = await execute_timer_action(
            action,
            ha_client,
            entity_index,
            entity_matcher,
            agent_id=agent_id,
            device_id=device_id,
            area_id=area_id,
            language=language,
            timezone=timezone,
            span_collector=span_collector,
        )
        if metadata:
            existing_metadata = result.get("metadata") if isinstance(result, dict) else None
            if isinstance(existing_metadata, dict):
                merged = dict(existing_metadata)
                merged.update(metadata)
                result["metadata"] = merged
            elif isinstance(result, dict):
                result["metadata"] = metadata
        return result

    def _handle_parse_miss(self, task: DispatchTask, response: str) -> TaskResult:
        # A clarifying question ("for how long?") reaches the user; only an
        # answer that is neither an action nor a question is a parse error.
        clarification = self._parse_miss_clarification(task, response)
        if clarification is not None:
            return clarification
        return self._error_result(
            AgentErrorCode.PARSE_ERROR,
            "I could not understand the timer command well enough to run it. Please try again.",
        )

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            agent_id="timer-agent",
            name="Timer Agent",
            description="Manages timers, alarms, reminders, and scheduled actions. Start, cancel, pause, resume, snooze and silence ringing timers. Sets alarms, schedules delayed actions and sleep timers. Reports timer status and remaining time.",
            skills=[
                "timer_set",
                "timer_cancel",
                "timer_pause",
                "timer_resume",
                "timer_snooze",
                "timer_query",
                "alarm",
                "reminder",
                "delayed_action",
                "sleep_timer",
            ],
            endpoint="local://timer-agent",
        )
