"""Opted-in helper alarms survive lookup failures and preserve satellite context."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import alarm_monitor as alarms

_ID = "input_datetime.bedroom"


def _helper(entity_id=_ID, state="2030-01-03 07:00:00"):
    return SimpleNamespace(
        entity_id=entity_id,
        friendly_name="Wake up",
        state=state,
        has_date=True,
        has_time=True,
        media_player="media_player.bedroom",
        origin_device_id="satellite-1",
        area="bedroom",
        language="de",
    )


@pytest.fixture
def env(monkeypatch):
    clock = Mock(wraps=datetime)
    clock.now.side_effect = lambda tz: datetime(2030, 1, 3, 7, 0, 10, tzinfo=UTC).astimezone(tz)
    monkeypatch.setattr(alarms, "datetime", clock)
    home = AsyncMock(return_value=SimpleNamespace(timezone="UTC"))
    monkeypatch.setattr("app.ha_client.home_context.home_context_provider.get", home)
    visible = AsyncMock(return_value=True)
    monkeypatch.setattr(alarms, "entity_is_visible", visible)
    index = AsyncMock()
    index.list_entries_async.return_value = [_helper()]
    dispatcher = AsyncMock()
    ha = AsyncMock()
    ha.render_template.return_value = _ID
    settings = AsyncMock()
    settings.get_value.return_value = "Morning alarm"
    monitor = alarms.AlarmMonitor(index, dispatcher, ha, settings_repo=settings)
    return SimpleNamespace(
        monitor=monitor, home=home, index=index, visible=visible, dispatch=dispatcher.dispatch, settings=settings, ha=ha
    )


async def test_loop_survives_transient_poll_failure_and_stop_cancels_pending_poll(env, monkeypatch):
    second = asyncio.Event()
    blocked = asyncio.Event()

    async def poll():
        if check.await_count == 1:
            raise OSError("temporarily unavailable")
        second.set()
        await blocked.wait()

    check = AsyncMock(side_effect=poll)
    monkeypatch.setattr(env.monitor, "_check_alarms", check)
    monkeypatch.setattr(alarms, "_CHECK_INTERVAL", 0)
    await env.monitor.start()
    try:
        await asyncio.wait_for(second.wait(), timeout=3)
    finally:
        await env.monitor.stop()
    assert env.monitor._task.cancelled()
    assert check.await_count == 2
    await env.monitor.stop()


@pytest.mark.parametrize("lookup", ["index", "labels", "visibility"])
async def test_failed_checks_are_retried_inside_the_ring_window_without_duplicate_delivery(env, lookup):
    if lookup == "index":
        env.index.list_entries_async.side_effect = [OSError("index unavailable"), [_helper()], [_helper()]]
    elif lookup == "labels":
        env.ha.render_template.side_effect = [TimeoutError(), _ID]
    else:
        env.visible.side_effect = [OSError("rules unavailable"), True]
    await env.monitor._check_alarms()
    assert not env.monitor.fired_today
    env.dispatch.assert_not_awaited()
    await env.monitor._check_alarms()
    await env.monitor._check_alarms()
    env.dispatch.assert_awaited_once()
    assert env.ha.render_template.await_count == (2 if lookup == "labels" else 1)
    env.visible.assert_awaited_with("timer-agent", _ID, env.index)
    request = env.dispatch.await_args.args[0]
    assert request.method == "message/send" and request.params["agent_id"] == "orchestrator"
    event = request.params["task"].context.background_event
    assert event.event_type == "alarm_notification"
    assert event.payload == {
        "alarm_name": "Wake up",
        "briefing": False,
        "entity_id": _ID,
        "origin_device_id": "satellite-1",
        "media_player": "media_player.bedroom",
        "origin_area": "bedroom",
        "language": "de",
    }


@pytest.mark.parametrize("fault", [TimeoutError(), SimpleNamespace(timezone="Unknown/Area")])
async def test_unavailable_home_timezone_and_settings_use_utc_and_default_label(env, fault):
    env.home.side_effect = [fault]
    env.settings.get_value.side_effect = OSError("settings unavailable")
    await env.monitor._check_alarms()
    env.ha.render_template.assert_awaited_once_with("{{ label_entities('agenthub_alarm') | join(',') }}")
    env.dispatch.assert_awaited_once()


@pytest.mark.parametrize("stage", ["home", "settings", "labels", "visibility"])
async def test_cancellation_of_lookup_aborts_poll_before_delivery(env, stage):
    operation = {
        "home": env.home,
        "settings": env.settings.get_value,
        "labels": env.ha.render_template,
        "visibility": env.visible,
    }[stage]
    operation.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await env.monitor._check_alarms()
    assert not env.monitor.fired_today
    env.dispatch.assert_not_awaited()


async def test_changing_label_invalidates_a_previous_positive_lookup_before_delivery(env):
    env.visible.return_value = False
    await env.monitor._check_alarms()
    env.settings.get_value.return_value = "Evening alarm"
    env.ha.render_template.return_value = "input_datetime.other"
    env.visible.return_value = True
    await env.monitor._check_alarms()
    assert env.ha.render_template.await_count == 2
    env.ha.render_template.assert_awaited_with("{{ label_entities('Evening alarm') | join(',') }}")
    env.dispatch.assert_not_awaited()
    assert not env.monitor.fired_today


async def test_monitor_without_template_access_never_discloses_or_rings_a_helper(env):
    monitor = alarms.AlarmMonitor(
        env.index, SimpleNamespace(dispatch=env.dispatch), ha_client=object(), settings_repo=env.settings
    )
    await monitor._check_alarms()
    env.visible.assert_not_awaited()
    env.dispatch.assert_not_awaited()


async def test_bad_states_and_one_failed_delivery_do_not_block_other_due_alarms(env, caplog):
    helpers = [
        _helper("input_datetime.unknown", "unknown"),
        _helper("input_datetime.bad", "07:xx"),
        _helper("input_datetime.other_day", "2030-01-02 07:00:00"),
        _helper(),
        _helper("input_datetime.second"),
    ]
    env.index.list_entries_async.return_value = helpers
    env.ha.render_template.return_value = ",".join(h.entity_id for h in helpers)
    env.dispatch.side_effect = [OSError("dispatcher unavailable"), None]
    await env.monitor._check_alarms()
    assert [
        c.args[0].params["task"].context.background_event.payload["entity_id"] for c in env.dispatch.await_args_list
    ] == [_ID, "input_datetime.second"]
    assert "Alarm notification dispatch failed" in caplog.text
