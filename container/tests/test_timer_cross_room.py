"""Exercise timer scopes from a parsed agent action to device-specific HA calls."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.action_executor import parse_actions
from app.agents.timer import TimerAgent
from app.agents.timer_executor import _destinations, _helpers, _scope
from app.entity import visibility
from app.ha_client.websocket import parse_entity_registry_rows


@pytest.fixture
def home(monkeypatch):
    rules = visibility._VisibilityRules(domain_include={"assist_satellite", "timer_list"})
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    monkeypatch.setattr(
        _destinations, "get_device_directory", lambda: SimpleNamespace(lookup=lambda _: None, area_name=str)
    )
    scheduler = AsyncMock()
    scheduler.list.return_value = []
    monkeypatch.setattr(_helpers, "_get_scheduler", lambda: scheduler)
    rows = []
    entries = {}
    states = {}
    timers = {}
    for device, room in [("counter", "Kitchen"), ("table", "Kitchen"), ("bed", "Bedroom")]:
        for domain in ("assist_satellite", "timer_list"):
            eid = f"{domain}.{device}"
            rows.append({"entity_id": eid, "device_id": device, "platform": "esphome"})
            entries[eid] = SimpleNamespace(entity_id=eid, area=room, friendly_name=device.title())
            states[eid] = "idle" if domain == "assist_satellite" else "1"
        timers[f"timer_list.{device}"] = [
            {"timer_id": "same-id", "name": "Tea", "status": "active", "remaining": 60, "created_duration": 300}
        ]

    async def service(domain, operation, *, entity_id, service_data, return_response):
        assert domain == "timer_list"
        if operation == "get_timers":
            return {entity_id: {"timers": list(timers[entity_id])}}
        if operation == "cancel_timer":
            assert service_data == {"timer_id": "same-id"}
            timers[entity_id].clear()
            return []
        raise AssertionError(operation)

    client = SimpleNamespace(
        get_entity_registry=AsyncMock(return_value=parse_entity_registry_rows(rows)),
        get_state=AsyncMock(side_effect=lambda eid: {"entity_id": eid, "state": states[eid]}),
        call_service=AsyncMock(side_effect=service),
    )
    index = SimpleNamespace(get_by_id=Mock(side_effect=entries.get), get_by_id_async=AsyncMock(side_effect=entries.get))
    agent = Mock()
    agent._get_current_task_context.return_value = SimpleNamespace(
        device_id="counter", area_id="Kitchen", language="en", timezone=None
    )

    async def run(operation, name="", **params):
        action = parse_actions(json.dumps({"action": operation, "entity": name, "parameters": params}))[0]
        return await TimerAgent._do_execute(agent, action, client, index, None, agent_id="timer-agent")

    return SimpleNamespace(run=run, client=client, timers=timers, states=states, scheduler=scheduler, rules=rules)


async def test_location_is_local_unless_explicitly_requested(home):
    result = await home.run("list_timers")
    assert result["success"] and result["speech"].count("Tea") == 1
    assert home.client.call_service.await_args.kwargs["entity_id"] == "timer_list.counter"
    result = await home.run("query_timer", "Tea", target_area="Kitchen")
    assert result["success"] and result["speech"].count("Tea") == 2
    assert "Table" in result["speech"] and "Counter" in result["speech"] and "Bedroom" not in result["speech"]
    result = await home.run("list_timers", timer_scope="all")
    assert result["success"] and result["speech"].count("Tea") == 3
    assert "Bedroom" in result["speech"] and not result["cacheable"]
    assert all(call.args[1] == "get_timers" for call in home.client.call_service.await_args_list)


async def test_explicit_room_changes_only_one_timer_even_with_identical_ha_ids(home):
    result = await home.run("cancel_timer", "Tea", target_area="Bedroom")
    assert result["success"] and result["entity_id"] == "timer_list.bed"
    assert not home.timers["timer_list.bed"]
    assert home.timers["timer_list.counter"] and home.timers["timer_list.table"]
    assert {c.kwargs["entity_id"] for c in home.client.call_service.await_args_list} == {"timer_list.bed"}
    home.scheduler.cancel.assert_not_awaited()


@pytest.mark.parametrize("action", ["start_timer", "cancel_timer", "stop_timer_ringing"])
async def test_two_satellites_in_same_area_ask_even_if_one_is_offline(home, action):
    home.states["assist_satellite.table"] = "unavailable"
    result = await home.run(action, target_area="Kitchen", duration="00:05:00")
    assert not result["success"] and result["voice_followup"]
    assert "Table" in result["speech"] and "Counter" in result["speech"]
    home.client.call_service.assert_not_awaited()
    home.scheduler.schedule.assert_not_awaited()


@pytest.mark.parametrize(
    "params",
    [
        {"target_area": "Unknown"},
        {"target_area": " "},
        {"target_area": ["Bedroom"]},
        {"timer_scope": "all"},
        {"timer_scope": "other"},
        {"timer_scope": "all", "target_area": "Bedroom"},
    ],
)
async def test_invalid_or_unbounded_change_never_targets_origin(home, params):
    result = await home.run("cancel_timer", "Tea", **params)
    assert not result["success"] and result["voice_followup"]
    home.client.call_service.assert_not_awaited()
    home.scheduler.cancel.assert_not_awaited()


async def test_offline_target_has_no_local_fallback_and_partial_reads_are_explicit(home):
    home.states["assist_satellite.bed"] = "unavailable"
    result = await home.run("start_timer", target_area="Bedroom", duration="00:02:00")
    assert not result["success"]
    home.client.call_service.assert_not_awaited()
    home.scheduler.schedule.assert_not_awaited()
    result = await home.run("list_timers", timer_scope="all")
    assert result["metadata"]["timer_summary"]["partial"]
    assert "Bedroom" in result["speech"] and result["speech"].count("Tea") == 2


async def test_remote_start_uses_requested_list_only(home):
    home.client.call_service.side_effect = None
    home.client.call_service.return_value = {"timer_list.bed": {"timer_id": "new"}}
    result = await home.run("start_timer", "Tea", target_area="Bedroom", duration="00:05:00")
    assert result["success"]
    home.client.call_service.assert_awaited_once_with(
        "timer_list",
        "create_timer",
        entity_id="timer_list.bed",
        service_data={"duration": 300, "name": "Tea"},
        return_response=True,
    )
    home.scheduler.schedule.assert_not_awaited()


async def test_remote_stop_routes_only_to_the_requested_device(monkeypatch, home):
    stop = AsyncMock(return_value={"success": True})
    monkeypatch.setattr("app.agents.timer_executor._native.stop_ringing", stop)
    assert (await home.run("stop_timer_ringing", target_area="Bedroom"))["success"]
    stop.assert_awaited_once()
    assert stop.await_args.args[-1] == "bed"
    home.client.call_service.assert_not_awaited()


async def test_hidden_satellite_never_appears_in_house_read_or_receives_room_change(home):
    home.rules.domain_include.remove("assist_satellite")
    home.rules.entity_include.update({"assist_satellite.counter", "assist_satellite.table"})
    result = await home.run("list_timers", timer_scope="all")
    assert result["success"] and "Bedroom" not in result["speech"]
    assert result["metadata"]["timer_summary"]["devices"] == 2
    assert not (await home.run("cancel_timer", "Tea", target_area="Bedroom"))["success"]
    assert all(c.kwargs["entity_id"] != "timer_list.bed" for c in home.client.call_service.await_args_list)


async def test_lookup_failure_never_changes_a_local_timer(monkeypatch, home):
    monkeypatch.setattr(_scope, "timer_destinations", AsyncMock(side_effect=TimeoutError))
    result = await home.run("cancel_timer", "Tea", target_area="Bedroom")
    assert not result["success"]
    home.client.call_service.assert_not_awaited()
    home.scheduler.cancel.assert_not_awaited()
