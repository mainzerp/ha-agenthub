"""Background actions must handle delivery failures and cancellation without duplicate writes."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest

from app.agents import background_actions as actions
from app.db.repository import EntityVisibilityRepository
from app.models.agent import BackgroundEvent


@pytest.fixture
def settings(monkeypatch):
    values = {"language": "en", "notification.profile": json.dumps({"tts_enabled": False})}
    monkeypatch.setattr(actions.SettingsRepository, "get_value", AsyncMock(side_effect=values.get))
    monkeypatch.setattr(EntityVisibilityRepository, "get_rules", AsyncMock(return_value=[]))
    return values


async def test_sleep_timer_rejects_non_player_even_with_no_visibility_rules(mock_ha_rest_client, settings):
    event = BackgroundEvent(event_type="sleep_media_stop", payload={"media_player": "light.desk"})
    result = await actions.handle_background_event(event, ha_client=mock_ha_rest_client)

    assert "not a media player" in result["error"]
    assert "action_executed" not in result
    mock_ha_rest_client.call_service.assert_not_awaited()


async def test_visibility_outage_prevents_delayed_write_and_notifies_origin(mock_ha_rest_client, settings):
    EntityVisibilityRepository.get_rules.side_effect = TimeoutError()
    event = BackgroundEvent(
        event_type="delayed_action",
        payload={"target_entity": "light.desk", "target_action": "light/turn_off", "origin_area": "office"},
    )
    result = await actions.handle_background_event(event, ha_client=mock_ha_rest_client)

    assert "not visible" in result["error"]
    assert "action_executed" not in result
    mock_ha_rest_client.call_service.assert_awaited_once_with(
        "persistent_notification", "create", None, {"message": result["error"], "title": "AgentHub"}
    )


async def test_sleep_timer_reports_original_failure_if_notice_also_fails(mock_ha_rest_client, settings, monkeypatch):
    event = BackgroundEvent(
        event_type="sleep_media_stop", payload={"media_player": "media_player.tv", "origin_area": "lounge"}
    )
    mock_ha_rest_client.call_service.side_effect = TimeoutError()
    notify = AsyncMock(side_effect=RuntimeError("channel unavailable"))
    monkeypatch.setattr(actions, "dispatch_text_notification", notify)
    result = await actions.handle_background_event(event, ha_client=mock_ha_rest_client)

    mock_ha_rest_client.call_service.assert_awaited_once_with("media_player", "media_stop", "media_player.tv")
    assert "media_player.tv" in result["error"] and "failed" in result["error"]
    assert "action_executed" not in result
    notify.assert_awaited_once()
    assert notify.await_args.kwargs["text"] == result["error"]
    assert notify.await_args.kwargs["metadata"].origin_area == "lounge"


@pytest.mark.parametrize(
    ("event_type", "payload"),
    [
        ("sleep_media_stop", {"media_player": "media_player.tv"}),
        ("delayed_action", {"target_entity": "light.desk", "target_action": "light/turn_on"}),
    ],
)
@pytest.mark.parametrize("stage", ["visibility", "write", "failure_notice"])
async def test_deferred_cancellation_propagates_without_further_attempts(
    mock_ha_rest_client, settings, event_type, payload, stage
):
    event = BackgroundEvent(event_type=event_type, payload={**payload, "origin_area": "office"})
    if stage == "visibility":
        EntityVisibilityRepository.get_rules.side_effect = asyncio.CancelledError()
    else:
        errors = [TimeoutError()] if stage == "failure_notice" else []
        mock_ha_rest_client.call_service.side_effect = [*errors, asyncio.CancelledError()]

    with pytest.raises(asyncio.CancelledError):
        await actions.handle_background_event(event, ha_client=mock_ha_rest_client)
    assert mock_ha_rest_client.call_service.await_count == {"visibility": 0, "write": 1, "failure_notice": 2}[stage]


async def test_reached_alarm_channel_prevents_retry_when_other_devices_are_offline(mock_ha_rest_client, settings):
    settings["notification.profile"] = json.dumps({"push_enabled": True, "push_targets": ["phone", "tablet"]})
    settings["language"] = "auto"
    mock_ha_rest_client.get_user_language.return_value = "en"
    mock_ha_rest_client.call_service.side_effect = [httpx.ConnectError("offline"), {}, httpx.ConnectError("offline")]
    event = BackgroundEvent(event_type="alarm_notification", payload={"alarm_name": "Morning"})
    result = await actions.handle_background_event(event, ha_client=mock_ha_rest_client)

    assert "delivery" not in result and "error" not in result
    message = {"message": "Alarm Morning has triggered", "title": "Morning"}
    assert mock_ha_rest_client.call_service.await_args_list == [
        call("persistent_notification", "create", None, message),
        call("notify", "phone", None, message),
        call("notify", "tablet", None, message),
    ]


async def test_push_cancellation_stops_before_next_device(mock_ha_rest_client, settings):
    settings["notification.profile"] = json.dumps(
        {"persistent_enabled": False, "push_enabled": True, "push_targets": ["phone", "tablet"]}
    )
    mock_ha_rest_client.call_service.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await actions.handle_background_event(
            BackgroundEvent(event_type="alarm_notification"), ha_client=mock_ha_rest_client
        )
    mock_ha_rest_client.call_service.assert_awaited_once()
    assert mock_ha_rest_client.call_service.await_args.args[:2] == ("notify", "phone")


@pytest.mark.parametrize(
    ("name", "completion", "expected"),
    [
        ("Timer", None, "The timer has finished"),
        ("Pasta", "  ", "Timer Pasta has finished"),
        ("Pasta", TimeoutError(), "Timer Pasta has finished"),
    ],
)
async def test_timer_uses_static_message_without_a_generated_announcement(
    mock_ha_rest_client, settings, monkeypatch, name, completion, expected
):
    settings["notification.profile"] = "invalid JSON"
    complete = AsyncMock(side_effect=[completion])
    monkeypatch.setattr("app.llm.client.complete", complete)

    await actions.dispatch_timer_notification(mock_ha_rest_client, name, "timer.kitchen")

    assert complete.await_count == int(name != "Timer")
    mock_ha_rest_client.call_service.assert_awaited_once_with(
        "persistent_notification", "create", None, {"message": expected, "title": name}
    )


async def test_cancelling_generated_timer_message_never_sends_fallback(mock_ha_rest_client, settings, monkeypatch):
    monkeypatch.setattr("app.llm.client.complete", AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await actions.dispatch_timer_notification(mock_ha_rest_client, "Baking", "timer.kitchen")
    mock_ha_rest_client.call_service.assert_not_awaited()


async def test_empty_missed_summary_sends_nothing(mock_ha_rest_client, settings):
    event = BackgroundEvent(event_type="timer_notification", payload={"missed": [None, "bad row"], "timezone": "UTC"})
    await actions.handle_background_event(event, ha_client=mock_ha_rest_client)
    mock_ha_rest_client.call_service.assert_not_awaited()


@pytest.mark.parametrize("delay", ["0", "invalid"])
async def test_no_satellite_continues_on_origin_registry_device(settings, delay):
    settings["orchestrator.voice_followup_delay"] = delay
    settings["notification.profile"] = json.dumps({"tts_to_listen_delay": 0})
    ha = SimpleNamespace(cached_entities_for_device=Mock(return_value=("sensor.battery",)), call_service=AsyncMock())
    index = SimpleNamespace(list_entries_async=AsyncMock(return_value=[]))
    await actions._run_voice_followup_after_conversation(
        ha, area_id="office", origin_device_id="phone", entity_index=index
    )

    ha.call_service.assert_awaited_once_with(
        "assist_pipeline", "run", None, {"start_stage": "stt", "end_stage": "tts", "device_id": "phone"}
    )


async def test_disabled_followup_skips_registry_and_pipeline(mock_ha_rest_client, settings):
    settings["notification.profile"] = json.dumps({"voice_followup_enabled": False})
    await actions._run_voice_followup_after_conversation(mock_ha_rest_client, origin_device_id="phone")
    mock_ha_rest_client.render_template.assert_not_awaited()
    mock_ha_rest_client.call_service.assert_not_awaited()


async def test_registry_followup_ha_rejection_is_logged_once(settings, caplog):
    settings["orchestrator.voice_followup_delay"] = "0"
    response = httpx.Response(400, text="Unknown device", request=httpx.Request("POST", "http://ha.invalid"))
    ha = SimpleNamespace(
        render_template=AsyncMock(side_effect=TimeoutError()),
        call_service=AsyncMock(
            side_effect=httpx.HTTPStatusError("rejected", request=response.request, response=response)
        ),
    )
    await actions._run_voice_followup_after_conversation(ha, origin_device_id="phone")

    ha.call_service.assert_awaited_once()
    assert "Unknown device" in caplog.text


async def test_legacy_template_client_resolves_origin_and_followup_device(settings):
    def response(text):
        return httpx.Response(200, text=text, request=httpx.Request("POST", "http://ha.invalid/api/template"))

    post = AsyncMock(side_effect=[response("sensor.power, media_player.desk"), response("  device_1  ")])
    ha = SimpleNamespace(_client=SimpleNamespace(post=post), call_service=AsyncMock())
    player = await actions._resolve_timer_playback_target(ha, origin_device_id="device_1", area=None)
    assert player == "media_player.desk"
    await actions._trigger_conversation_continuation(ha, player, None, {"tts_to_listen_delay": 0})

    assert [request.args[0] for request in post.await_args_list] == ["/api/template", "/api/template"]
    assert "device_1" in post.await_args_list[0].kwargs["json"]["template"]
    assert player in post.await_args_list[1].kwargs["json"]["template"]
    ha.call_service.assert_awaited_once_with(
        "assist_pipeline", "run", None, {"start_stage": "stt", "end_stage": "tts", "device_id": "device_1"}
    )
