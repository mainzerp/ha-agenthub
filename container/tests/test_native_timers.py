"""Timer dispatch across HA timer lists and pre-existing scheduler rows."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.agents import timer
from app.agents.timer_executor import _helpers, _native, execute_timer_action

LIST = "timer_list.show"
TIMER = {"timer_id": "one", "status": "active", "name": "Tea", "created_duration": 300.0, "remaining": 93.3}
LEGACY = {"id": 8, "kind": "plain", "logical_name": "Tea", "origin_device_id": "show", "state": "pending"}


def snapshot(*timers):
    return {LIST: {"timers": list(timers)}}


@pytest.fixture
def devices(monkeypatch):
    scheduler = AsyncMock()
    scheduler.list.return_value = []
    monkeypatch.setattr(_helpers, "_get_scheduler", lambda: scheduler)
    monkeypatch.setattr(_native, "resolve_timer_list", AsyncMock(return_value=LIST))
    return AsyncMock(), scheduler


async def execute(client, action, name="", device="show", **params):
    return await execute_timer_action(
        {"action": action, "entity": name, "parameters": params},
        client,
        None,
        None,
        device_id=device,
        area_id="kitchen",
    )


@pytest.mark.parametrize("name", ["Tea", ""])
async def test_native_create_uses_only_returned_identity(devices, name):
    client, scheduler = devices
    client.call_service.return_value = {LIST: {"timer_id": "issued"}}
    result = await execute(
        client, "start_timer", name, duration="00:05:00", timer_id="fake", entity_id="timer_list.other"
    )
    data = {"duration": 300, "name": name} if name else {"duration": 300}
    client.call_service.assert_awaited_once_with(
        "timer_list", "create_timer", entity_id=LIST, service_data=data, return_response=True
    )
    assert result["success"] and not result["cacheable"]
    assert result["metadata"] == {"timer_list": LIST, "native_timer_id": "issued"}
    scheduler.schedule.assert_not_awaited()


@pytest.mark.parametrize(
    "response", [TimeoutError(), None, [], {}, {LIST: {"timer_id": " "}}, {"other": {"timer_id": "id"}}]
)
async def test_uncertain_create_never_replays_or_schedules(devices, response):
    client, scheduler = devices
    client.call_service.side_effect = [response]
    result = await execute(client, "start_timer", duration="00:05:00")
    assert not result["success"] and "confirm" in result["speech"]
    client.call_service.assert_awaited_once()
    scheduler.schedule.assert_not_awaited()


@pytest.mark.parametrize(
    ("action", "service", "before", "after"),
    [
        ("pause_timer", "pause_timer", TIMER, [dict(TIMER, status="paused")]),
        ("resume_timer", "unpause_timer", dict(TIMER, status="paused"), [TIMER]),
        ("cancel_timer", "cancel_timer", TIMER, []),
        ("finish_timer", "finish_timer", TIMER, []),
        ("extend_timer", "add_time", TIMER, [dict(TIMER, remaining=153.0)]),
    ],
)
async def test_control_uses_original_duration_and_checks_same_id(devices, action, service, before, after):
    client, scheduler = devices
    other = dict(TIMER, timer_id="other", created_duration=600)
    client.call_service.side_effect = [snapshot(other, before), [], snapshot(other, *after)]
    result = await execute(client, action, timer_duration="00:05:00", duration="00:01:00", timer_id="other")
    assert result["success"] and result["metadata"]["native_timer_id"] == "one"
    read = call(
        "timer_list", "get_timers", entity_id=LIST, service_data={"status": ["active", "paused"]}, return_response=True
    )
    data = {"timer_id": "one"}
    if action == "extend_timer":
        data["duration"] = 60
    write = call("timer_list", service, entity_id=LIST, service_data=data, return_response=False)
    assert client.call_service.await_args_list == [read, write, read]
    scheduler.cancel.assert_not_awaited()
    scheduler.schedule.assert_not_awaited()


@pytest.mark.parametrize("response", [None, snapshot(TIMER), snapshot(TIMER, {}), snapshot(TIMER, TIMER)])
async def test_missing_or_unconfirmed_snapshot_never_falls_through(devices, response):
    client, scheduler = devices
    client.call_service.side_effect = [response, [], response]
    scheduler.list.return_value = [dict(LEGACY, logical_name="Coffee")]
    result = await execute(client, "cancel_timer", "Tea")
    assert not result["success"]
    assert client.call_service.await_count == (3 if response == snapshot(TIMER) else 1)
    scheduler.cancel.assert_not_awaited()


@pytest.mark.parametrize("legacy", [True, False])
async def test_ambiguous_names_within_and_across_owners_ask_first(devices, legacy):
    client, scheduler = devices
    if legacy:
        scheduler.list.return_value = [LEGACY]
        client.call_service.return_value = snapshot(TIMER)
    else:
        client.call_service.return_value = snapshot(TIMER, dict(TIMER, timer_id="two"))
    result = await execute(client, "cancel_timer", "Tea")
    assert not result["success"] and result["voice_followup"]
    client.call_service.assert_awaited_once()
    scheduler.cancel.assert_not_awaited()


async def test_legacy_and_native_lists_share_only_this_device(devices):
    client, scheduler = devices
    scheduler.list.return_value = [dict(LEGACY, logical_name="Coffee"), dict(LEGACY, origin_device_id="other")]
    client.call_service.return_value = snapshot(
        dict(TIMER, status="paused"), dict(TIMER, name="Old", status="finished")
    )
    result = await execute(client, "list_timers")
    assert result["success"] and "Coffee" in result["speech"] and "Old" not in result["speech"]
    assert result["speech"].count("Tea") == 1
    result = await execute(client, "query_timer", "Tea")
    assert result["new_state"] == "paused" and "1 minute and 34 seconds" in result["speech"]
    result = await execute(client, "cancel_timer", "Coffee")
    assert result["success"]
    scheduler.cancel.assert_awaited_once_with(id_=8)
    assert all(c.args[1] == "get_timers" for c in client.call_service.await_args_list)


@pytest.mark.parametrize("device", [None, "unsupported"])
async def test_without_list_existing_scheduler_owns_countdown(devices, device):
    client, scheduler = devices
    _native.resolve_timer_list.return_value = None
    result = await execute(client, "start_timer", device=device, duration="00:03:00")
    assert result["success"]
    scheduler.schedule.assert_awaited_once()
    assert scheduler.schedule.await_args.kwargs["origin_device_id"] == device
    client.call_service.assert_not_awaited()


async def test_notification_stays_internal(devices):
    client, scheduler = devices
    result = await execute(
        client, "start_timer_with_notification", duration="00:03:00", notification_message="Check tea"
    )
    assert result["success"]
    scheduler.schedule.assert_awaited_once()
    _native.resolve_timer_list.assert_not_awaited()
    client.call_service.assert_not_awaited()


async def test_silence_requires_one_device_and_no_selective_timer(monkeypatch, devices):
    client, scheduler = devices
    stop = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(_native, "stop_ringing", stop)
    assert (await execute(client, "stop_timer_ringing", device=None))["voice_followup"]
    assert (await execute(client, "stop_timer_ringing", "Tea"))["voice_followup"]
    assert (await execute(client, "stop_timer_ringing"))["success"]
    stop.assert_awaited_once_with(client, None, "show")
    _native.resolve_timer_list.assert_not_awaited()
    scheduler.cancel.assert_not_awaited()


@pytest.mark.parametrize("target_id", [None, "other"])
async def test_explicit_target_never_silently_uses_origin(monkeypatch, devices, target_id):
    client, scheduler = devices
    target = SimpleNamespace(
        device_id=target_id, area_id="kitchen", area_name="Kitchen", entity_id="assist_satellite.other"
    )
    monkeypatch.setattr(timer, "resolve_satellite_target_name", AsyncMock(return_value=(target, None)))
    agent = Mock()
    agent._get_current_task_context.return_value = SimpleNamespace(
        device_id="show", area_id="kitchen", language="en", timezone=None
    )
    action = {"action": "start_timer", "parameters": {"target_satellite": "Other", "duration": "00:05:00"}}
    client.call_service.return_value = {LIST: {"timer_id": "issued"}}
    result = await timer.TimerAgent._do_execute(agent, action, client, None, None, agent_id="timer-agent")
    if target_id:
        assert result["success"] and result["metadata"]["satellite_targeting"]["device_id"] == target_id
        _native.resolve_timer_list.assert_awaited_once_with(client, None, target_id, require_create=True)
    else:
        assert result["voice_followup"]
        _native.resolve_timer_list.assert_not_awaited()
        client.call_service.assert_not_awaited()
    scheduler.schedule.assert_not_awaited()
