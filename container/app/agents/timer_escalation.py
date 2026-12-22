"""One optional reminder on a second satellite for an uninterrupted native timer ring."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

from app.db.repository import SatelliteProfileRepository
from app.ha_client.devices import get_device_directory
from app.ha_client.rest import allow_internal_ha_service_calls

from . import background_actions
from .satellite_targeting import satellite_status
from .timer_executor._native_target import _state_value, _targets

_LOGGER = logging.getLogger(__name__)


def _changed(state: dict) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(state["last_changed"])
    except (KeyError, TypeError, ValueError):
        return None
    return stamp if stamp.tzinfo else None


class TimerEscalationMonitor:
    """Consume HA state edges without blocking the WebSocket reader or polling sensors."""

    def __init__(self, ha_client: Any, entity_index: Any) -> None:
        self._client = ha_client
        self._index = entity_index
        self._pending: dict[str, asyncio.Task] = {}
        self._seen: dict[str, datetime] = {}
        self._closed = False

    def on_state_changed(self, event: dict) -> None:
        data = event.get("data") or {}
        sensor = data.get("entity_id")
        if self._closed or not isinstance(sensor, str) or not sensor.startswith("binary_sensor."):
            return
        new = data.get("new_state")
        if _state_value(new, sensor) != "on":
            if task := self._pending.get(sensor):
                task.cancel()
            return
        # Attribute changes, reconnect snapshots and restored states are not new rings.
        if _state_value(data.get("old_state"), sensor) != "off":
            return
        device = self._client.timer_ringing_device_hint(sensor)
        if not device:
            return
        stamp = _changed(new)
        if stamp is None or (sensor in self._seen and stamp <= self._seen[sensor]):
            return
        self._seen[sensor] = stamp
        if previous := self._pending.get(sensor):
            previous.cancel()
        task = asyncio.create_task(self._watch(device, sensor, stamp), name="timer-escalation")
        self._pending[sensor] = task

        def release(done: asyncio.Task) -> None:
            if self._pending.get(sensor) is done:
                self._pending.pop(sensor)

        task.add_done_callback(release)

    async def stop(self) -> None:
        self._closed = True
        tasks = list(self._pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._pending.clear()
        self._seen.clear()

    async def _watch(self, device: str, sensor: str, stamp: datetime) -> None:
        try:
            config = (await SatelliteProfileRepository.get(device)).timer_escalation
            if config is None or config.target_device_id == device:
                return
            await asyncio.sleep(config.delay_seconds)
            if (await SatelliteProfileRepository.get(device)).timer_escalation != config:
                return
            async with asyncio.timeout(15):
                if not (await background_actions._load_notification_profile()).get("tts_enabled", True):
                    return
                language = await background_actions._resolve_notification_language(self._client)
                message = await background_actions._localize_text("A timer is still ringing.", language)
                target = await self._verified_target(device, config.target_device_id, sensor, stamp)
                if not target or (await SatelliteProfileRepository.get(device)).timer_escalation != config:
                    return
                origin = get_device_directory().lookup(device)
                if origin and origin.name:
                    message = f"{origin.name}. {message}"
                # No player fallback, follow-up, extra ring, or retry after an uncertain write.
                with allow_internal_ha_service_calls("timer-agent"):
                    await background_actions._notify_satellite_announce(self._client, target, message)
        except Exception:
            _LOGGER.warning("Could not escalate a native timer ring", exc_info=True)

    async def _verified_target(self, device: str, destination: str, sensor: str, stamp: datetime) -> str | None:
        source = await _targets(self._client, self._index, device, "binary_sensor")
        if not source or source[1] != sensor:
            return None
        target = await _targets(self._client, self._index, destination)
        if not target or target[0] == source[0]:
            return None
        source_row, target_row, ring = await asyncio.gather(
            self._client.get_state(source[0]), self._client.get_state(target[0]), self._client.get_state(sensor)
        )
        # A missed off/on pair during reconnect starts a different ringing interval.
        if _state_value(ring, sensor) != "on" or _changed(ring) != stamp:
            return None
        if not _state_value(source_row, source[0]) or _state_value(target_row, target[0]) != "idle":
            return None
        features = (target_row.get("attributes") or {}).get("supported_features")
        if satellite_status("idle", features).supports_announce is not True:
            return None
        return target[0]
