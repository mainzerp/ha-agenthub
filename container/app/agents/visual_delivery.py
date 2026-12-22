"""Optional display delivery for successful, device-scoped Assist turns."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Protocol

from app.models.agent import ActionExecuted, TaskContext
from app.models.visual import WeatherForecast, parse_visual_response

logger = logging.getLogger(__name__)
_DISPLAY_TIMEOUT_S = 2.0


class DisplayAdapter(Protocol):
    """Implementations must support the exact device or decline delivery. Never broadcast."""

    async def show(self, *, device_id: str, conversation_id: str, visual: WeatherForecast) -> None: ...


def visual_from_result(result: dict[str, Any] | None) -> WeatherForecast | None:
    """Accept only typed data backed by the same successful action in the A2A envelope."""
    if not result or result.get("error") or result.get("actions_executed"):
        return None
    metadata = result.get("metadata")
    if not isinstance(metadata, dict) or "visual_response" not in metadata:
        return None
    visual = parse_visual_response(metadata["visual_response"])
    if visual is None:
        return None
    action = result.get("action_executed")
    if isinstance(action, ActionExecuted):
        action = action.model_dump()
    if (
        not isinstance(action, dict)
        or action.get("success") is not True
        or action.get("multi_action")
        or action.get("noop")
        or action.get("action") != "query_weather_forecast"
        or action.get("entity_id") != visual.entity_id
    ):
        return None
    return visual


class DisplayDelivery:
    """Keep at most one pending update per display without awaiting it on the speech path."""

    def __init__(self) -> None:
        self._pending: dict[str, asyncio.Task[None]] = {}

    def submit(
        self, adapter: DisplayAdapter, context: TaskContext | None, conversation_id: str, visual: WeatherForecast
    ) -> None:
        if context is None or context.source != "ha" or context.background_event or context.sequential_send:
            return
        device_id = context.device_id
        # A HA registry device ID must be a single concrete target. No area or conversation fallback.
        if not device_id or not re.fullmatch(r"[0-9a-f]{32}", device_id):
            return

        async def deliver() -> None:
            try:
                async with asyncio.timeout(_DISPLAY_TIMEOUT_S):
                    await adapter.show(device_id=device_id, conversation_id=conversation_id, visual=visual)
            except Exception:
                logger.debug("Visual response delivery failed or timed out")
            finally:
                if self._pending.get(device_id) is asyncio.current_task():
                    self._pending.pop(device_id, None)

        previous = self._pending.get(device_id)
        if previous is not None:
            previous.cancel()
        self._pending[device_id] = asyncio.create_task(deliver(), name="assist-display")
