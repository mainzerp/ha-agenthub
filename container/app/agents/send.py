"""Deliver prepared content to a mapped device or visible Assist satellites."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict

from app.agents.background_actions import _notify_satellite_announce
from app.agents.base import BaseAgent, _render_prompt_template
from app.agents.decorator import agent
from app.agents.personalization import requester_display_name
from app.agents.send_satellites import SendSatellite, list_send_satellites, revalidate_send_satellites
from app.analytics.tracer import _optional_span
from app.db.repository import SendDeviceMappingRepository, SettingsRepository
from app.models.agent import (
    AgentCard,
    AgentErrorCode,
    DispatchTask,
    TaskResult,
)
from app.util.ha_template import neutralize_ha_template

logger = logging.getLogger(__name__)

# Prefix used by orchestrator to pass content in the condensed task
_CONTENT_SEPARATOR = "|||CONTENT|||"

# Shared by the @agent registration and agent_card so both stay identical.
_SEND_AGENT_DESCRIPTION = (
    "Sends or delivers researched content, information, or messages "
    "to a person or device, including messages the user dictates verbatim. "
    "Use for sending to a named person or device and for spoken announcements to one or more rooms, "
    "individual satellites or the whole house, including exclusions. Preserve all destinations and exceptions. "
    "Examples: 'send the recipe to Laura Handy', "
    "'send Anna the message: I am running late'."
)

# User-facing send-flow speech keyed by message id, then language key.
# English is the default; resolve via ``localized_send_speech``.
_SEND_SPEECH: dict[str, dict[str, str]] = {
    "sent": {
        "en": "Content sent to {name}.",
        "de": "Inhalt an {name} gesendet.",
    },
    "announcement_sent": {
        "en": "Announcement sent to {name}.",
        "de": "Durchsage an {name} gesendet.",
    },
    "announcement_partial": {
        "en": "Announcement sent to {name}. Delivery to {failed} was not confirmed.",
        "de": "Durchsage an {name} gesendet. Für {failed} fehlt die Bestätigung.",
    },
    "unclear_audience": {
        "en": "I could not confirm all recipients and exceptions. Nothing was sent.",
        "de": "Ich konnte die Ziele und Ausnahmen nicht eindeutig zuordnen. Ich habe nichts gesendet.",
    },
    "no_content": {
        "en": "No content provided for delivery.",
        "de": "Es wurde kein Inhalt zum Senden übergeben.",
    },
    "no_target": {
        "en": "Could not determine target device from request.",
        "de": "Ich konnte das Zielgerät nicht erkennen.",
    },
    "no_mapping": {
        "en": "No matching send device mapping is configured. Please add it in the dashboard under Send Devices.",
        "de": "Für dieses Ziel ist kein passendes Sendegerät eingerichtet. "
        "Bitte lege es im Dashboard unter Send Devices an.",
    },
    "unknown_device_type": {
        "en": "Cannot deliver to {name}: unknown device type '{device_type}'. "
        "Please reconfigure it in the dashboard under Send Devices.",
        "de": "Ich kann nicht an {name} senden: unbekannter Gerätetyp '{device_type}'. "
        "Bitte richte es im Dashboard unter Send Devices neu ein.",
    },
    "ha_unavailable": {
        "en": "I could not reach the smart home system to deliver to {name}.",
        "de": "Ich konnte das Smart-Home-System nicht erreichen, um an {name} zu senden.",
    },
    "delivery_failed": {
        "en": "Sorry, I could not deliver the content to {name}.",
        "de": "Entschuldigung, ich konnte den Inhalt nicht an {name} senden.",
    },
    # Orchestrator sequential-send fallbacks (content leg failed or empty).
    "no_content_available": {
        "en": "No content available to send.",
        "de": "Es ist kein Inhalt zum Senden vorhanden.",
    },
    "content_unavailable": {
        "en": "I could not prepare the content to send.",
        "de": "Ich konnte den Inhalt zum Senden nicht vorbereiten.",
    },
    # Notification title when the sender is known (HA user or voice match).
    "notify_title_from": {
        "en": "Message from {name}",
        "de": "Nachricht von {name}",
    },
}


class _Audience(BaseModel):
    """A closed vocabulary of scopes and labels, never HA service parameters."""

    model_config = ConfigDict(extra="forbid", strict=True)
    scope: Literal["mapping", "selected", "all", "unclear"]
    include: list[str]
    exclude: list[str]

    def select(self, satellites: list[SendSatellite]) -> list[SendSatellite]:
        if self.scope not in ("selected", "all") or bool(self.include) != (self.scope == "selected"):
            return []
        labels: dict[str, set[str]] = {}
        for sat in satellites:
            labels.setdefault(f"device:{sat.name}", set()).add(sat.entity_id)
            if sat.area:
                labels.setdefault(f"room:{sat.area}", set()).add(sat.entity_id)
        for label in self.include + self.exclude:
            if label not in labels or (label.startswith("device:") and len(labels[label]) != 1):
                return []
        if self.scope == "all":
            selected = {sat.entity_id for sat in satellites if not sat.is_origin}
        else:
            selected = set().union(*(labels[label] for label in self.include))
        for label in self.exclude:
            selected.difference_update(labels[label])
        return [sat for sat in satellites if sat.entity_id in selected]


# Notification title when the sender is unknown.
_DEFAULT_NOTIFY_TITLE = "HA-AgentHub"


def localized_send_speech(message_id: str, language: str | None, **values: str) -> str:
    """Return the send-flow speech for ``message_id`` in ``language`` (English fallback)."""
    lang_key = "de" if (language or "en").lower().startswith("de") else "en"
    templates = _SEND_SPEECH[message_id]
    return templates.get(lang_key, templates["en"]).format(**values)


@agent(
    agent_id="send-agent",
    name="Send Agent",
    description=_SEND_AGENT_DESCRIPTION,
    skills=["send_message", "deliver_content", "notify_device", "announce"],
    needs_entity_matcher=False,
    db_gated=True,
    expected_latency="low",
)
class SendAgent(BaseAgent):
    """Send via a configured notify/TTS mapping or native Assist announcements."""

    def __init__(self, ha_client=None, entity_index=None) -> None:
        super().__init__(ha_client=ha_client, entity_index=entity_index)

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            agent_id="send-agent",
            name="Send Agent",
            description=_SEND_AGENT_DESCRIPTION,
            skills=["send_message", "deliver_content", "notify_device", "announce"],
            endpoint="local://send-agent",
            expected_latency="low",
        )

    async def handle_task(self, task: DispatchTask) -> TaskResult:
        """Deliver content to the target device."""
        description = task.description or ""
        span_collector = task.span_collector
        language = (task.context.language if task.context else "en") or "en"

        # Parse target and content from the orchestrator-assembled description
        if _CONTENT_SEPARATOR in description:
            target_part, content = description.split(_CONTENT_SEPARATOR, 1)
        else:
            return self._error_result(
                AgentErrorCode.PARSE_ERROR,
                localized_send_speech("no_content", language),
            )

        target_text = target_part.strip()
        if not target_text:
            return self._error_result(
                AgentErrorCode.PARSE_ERROR,
                localized_send_speech("no_target", language),
            )

        content = content.strip()
        if not content:
            return self._error_result(AgentErrorCode.PARSE_ERROR, localized_send_speech("no_content", language))

        origin = task.context.device_id if task.context else None
        satellites = await list_send_satellites(self._entity_index, self._ha_client, origin)
        mapping = await SendDeviceMappingRepository.find_by_name(target_text)
        # An exact, isolated mapping from the classifier needs no further interpretation.
        # A name embedded in prose could be an exception. It is only a candidate.
        if satellites or not mapping:
            mapping = mapping or await SendDeviceMappingRepository.find_in_text(target_text)
            if not mapping and not satellites:
                return self._error_result(
                    AgentErrorCode.ENTITY_NOT_FOUND, localized_send_speech("no_mapping", language)
                )
            audience = await self._select_audience(target_text, mapping, satellites, span_collector)
            if audience is not None and (selected := audience.select(satellites)):
                return await self._announce(selected, content, origin, language, span_collector)
            if not mapping or not audience or audience.scope != "mapping" or audience.include or audience.exclude:
                return self._error_result(
                    AgentErrorCode.ENTITY_NOT_FOUND,
                    localized_send_speech("unclear_audience", language),
                    recoverable=False,
                )

        # Sender: the requesting person -- the request's HA user (person.*
        # name), else the voice-identified speaker (unverified) -- wording
        # only, "" when unknown.
        sender_name = requester_display_name(task.context)

        # Format content for channel (optional LLM call)
        formatted_content = await self._format_content(
            content,
            mapping["device_type"],
            mapping["display_name"],
            span_collector=span_collector,
            sender_name=sender_name,
        )

        # Deliver
        device_type = mapping["device_type"]
        if device_type not in ("notify", "tts"):
            logger.error("Unknown device_type %r in send-device mapping for %r", device_type, mapping["display_name"])
            return self._error_result(
                AgentErrorCode.ACTION_FAILED,
                localized_send_speech(
                    "unknown_device_type", language, name=mapping["display_name"], device_type=str(device_type)
                ),
            )
        try:
            if device_type == "notify":
                async with _optional_span(span_collector, "ha_call", agent_id="send-agent") as span:
                    title = (
                        localized_send_speech("notify_title_from", language, name=sender_name)
                        if sender_name
                        else _DEFAULT_NOTIFY_TITLE
                    )
                    await self._deliver_notify(mapping["ha_service_target"], formatted_content, title=title)
                    span["metadata"]["service"] = "notify"
                    span["metadata"]["target"] = mapping["ha_service_target"]
            else:
                async with _optional_span(span_collector, "ha_call", agent_id="send-agent") as span:
                    await self._deliver_tts(mapping["ha_service_target"], formatted_content)
                    span["metadata"]["service"] = "tts"
                    span["metadata"]["target"] = mapping["ha_service_target"]
        except httpx.HTTPError:
            logger.warning("Delivery to %s failed: HA unreachable", mapping["display_name"], exc_info=True)
            return self._error_result(
                AgentErrorCode.HA_UNAVAILABLE,
                localized_send_speech("ha_unavailable", language, name=mapping["display_name"]),
                recoverable=False,
            )
        except Exception:
            logger.exception("Delivery to %s failed", mapping["display_name"])
            return self._error_result(
                AgentErrorCode.ACTION_FAILED,
                localized_send_speech("delivery_failed", language, name=mapping["display_name"]),
            )

        return TaskResult(speech=localized_send_speech("sent", language, name=mapping["display_name"]))

    async def _select_audience(
        self, target_text: str, mapping: dict | None, satellites: list[SendSatellite], span_collector
    ) -> _Audience | None:
        """Keep the message and HA service targets out of the selection prompt."""
        data = {
            "request": target_text,
            "mapping": {"name": mapping["display_name"], "channel": mapping["device_type"]} if mapping else None,
            "satellites": [
                {
                    "device": f"device:{sat.name}",
                    "room": f"room:{sat.area}" if sat.area else None,
                    "aliases": sat.aliases,
                    "origin": sat.is_origin,
                }
                for sat in satellites
            ],
        }
        try:
            messages = [
                {"role": "system", "content": await self._load_prompt_async("send_targets")},
                {"role": "user", "content": self._wrap_user_input(json.dumps(data, ensure_ascii=False))},
            ]
            async with _optional_span(span_collector, "llm_call", agent_id="send-agent") as span:
                span["metadata"]["purpose"] = "send_targets"
                answer = await self._call_llm(messages, span_collector=span_collector, max_tokens=384)
                return _Audience.model_validate_json(answer)
        except Exception:
            logger.warning("Could not validate send recipients")
            return None

    async def _announce(
        self, selected: list[SendSatellite], content: str, origin: str | None, language: str, span_collector
    ) -> TaskResult:
        """Submit each announcement once, with no fallback after an uncertain result."""
        available = await revalidate_send_satellites(self._entity_index, self._ha_client, origin, selected)

        async def submit(sat: SendSatellite) -> bool:
            async with _optional_span(span_collector, "ha_call", agent_id="send-agent") as span:
                span["metadata"].update(service="assist_satellite.announce", target=sat.entity_id)
                return await _notify_satellite_announce(self._ha_client, sat.entity_id, content)

        outcomes = await asyncio.gather(*(submit(sat) for sat in available))
        sent = {sat.entity_id for sat, ok in zip(available, outcomes, strict=True) if ok}
        names = ", ".join(sat.name for sat in selected if sat.entity_id in sent)
        failed = ", ".join(sat.name for sat in selected if sat.entity_id not in sent)
        if not failed:
            return TaskResult(speech=localized_send_speech("announcement_sent", language, name=names))
        result = self._error_result(
            AgentErrorCode.ACTION_FAILED,
            localized_send_speech("announcement_partial", language, name=names, failed=failed)
            if sent
            else localized_send_speech("delivery_failed", language, name=failed),
            recoverable=False,
        )
        result.metadata["partial_failure"] = bool(sent)
        return result

    async def _format_content(
        self,
        content: str,
        delivery_type: str,
        target_name: str,
        span_collector=None,
        sender_name: str = "",
    ) -> str:
        """Optionally format content via LLM for the delivery channel.

        ``sender_name`` is the sanitized name of the requesting person (the
        request's HA user, else the voice-identified speaker; "" when
        unknown); the prompt writes the message from their perspective.
        """
        try:
            prompt_template = await self._load_prompt_async("send")
            wrapped_content = self._wrap_user_input(content)
            prompt = _render_prompt_template(
                prompt_template,
                delivery_type=delivery_type,
                target_name=target_name,
                sender_name=sender_name,
                content=wrapped_content,
            )
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": wrapped_content},
            ]
            async with _optional_span(span_collector, "llm_call", agent_id="send-agent") as span:
                result = await self._call_llm(
                    messages, span_collector=span_collector, max_tokens=1024 if delivery_type == "notify" else 512
                )
                span["metadata"]["model"] = "send-agent"
                span["metadata"]["delivery_type"] = delivery_type
                span["metadata"]["llm_response"] = (result or "")[:500]
            if result and result.strip():
                return result.strip()
        except Exception:
            logger.warning("LLM formatting failed, using raw content", exc_info=True)
        return content

    async def _deliver_notify(self, service_target: str, content: str, title: str = _DEFAULT_NOTIFY_TITLE) -> None:
        """Send via HA notify.* service (smartphone push)."""
        await self._ha_client.call_service(
            "notify",
            service_target,
            None,
            {"message": neutralize_ha_template(content), "title": neutralize_ha_template(title)},
        )
        logger.info("Notify sent to %s", service_target)

    async def _deliver_tts(self, media_player_entity: str, content: str) -> None:
        """Send via TTS to a satellite media_player entity."""
        tts_engine = await SettingsRepository.get_value("tts.engine", "tts.google_translate_say")
        await self._ha_client.call_service(
            "tts",
            "speak",
            tts_engine,
            {"media_player_entity_id": media_player_entity, "message": content},
        )
        logger.info("TTS sent to %s", media_player_entity)
