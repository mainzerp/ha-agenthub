"""Timer queries across visible satellites and both countdown owners."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.timer_executor import _helpers, _multi_read
from app.entity import visibility
from app.ha_client.websocket import parse_entity_registry_rows


def _timer(name="Tea", **kwargs):
    timer = {"name": name, "timer_id": "local-id", "status": "active", "remaining": 92.4, "created_duration": 300}
    return {**timer, **kwargs}


def _scheduled(device, name, **kwargs):
    row = {
        "logical_name": name,
        "origin_device_id": device,
        "kind": "plain",
        "state": "pending",
        "duration_seconds": 180,
        "fires_at": int(time.time()) + 85,
    }
    return {**row, **kwargs}


@pytest.fixture
def home(monkeypatch):
    rules = visibility._VisibilityRules(domain_include={"assist_satellite", "timer_list"})
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    scheduler = AsyncMock()
    scheduler.list.return_value = []
    monkeypatch.setattr(_helpers, "_get_scheduler", lambda: scheduler)
    targets, registry = [], []
    states, timers = {}, {}
    for number, area in enumerate(("Kitchen", "Hall", "Kitchen", "Office", "Garage")):
        device = f"device{number}"
        satellite = f"assist_satellite.show{number}"
        targets.append(
            SimpleNamespace(device_id=device, entity_id=satellite, name="Show", area_id=area.lower(), area_name=area)
        )
        timer_list = f"timer_list.show{number}"
        registry.extend({"entity_id": eid, "device_id": device} for eid in (satellite, timer_list))
        states[satellite] = "idle"
        states[timer_list] = "0"
        timers[timer_list] = []

    async def read(domain, service, *, entity_id, service_data, return_response):
        assert (domain, service) == ("timer_list", "get_timers")
        assert service_data == {"status": ["active", "paused"]} and return_response
        return {entity_id: {"timers": timers[entity_id]}}

    client = SimpleNamespace(
        get_entity_registry=AsyncMock(side_effect=lambda: parse_entity_registry_rows(registry)),
        get_state=AsyncMock(side_effect=lambda eid: {"entity_id": eid, "state": states[eid]}),
        call_service=AsyncMock(side_effect=read),
    )
    index = SimpleNamespace(
        get_by_id=Mock(side_effect=AssertionError),
        get_by_id_async=AsyncMock(side_effect=lambda eid: SimpleNamespace(entity_id=eid, friendly_name="Device")),
    )

    async def query(selected=None, operation="list_timers", name="", **params):
        result = await _multi_read.read_device_timers(
            {"action": operation, "entity": name, "parameters": params},
            client,
            index,
            targets[:2] if selected is None else selected,
        )
        assert result["cacheable"] is False
        assert all(c.args == ("timer_list", "get_timers") for c in client.call_service.await_args_list)
        assert all(c[0] == "list" for c in scheduler.mock_calls)
        return result

    return SimpleNamespace(
        targets=targets,
        rules=rules,
        client=client,
        scheduler=scheduler,
        timers=timers,
        states=states,
        registry=registry,
        query=query,
    )


async def test_named_timers_on_two_shows_and_scheduler_owners(home):
    home.timers["timer_list.show0"] = [_timer()]
    home.timers["timer_list.show1"] = [_timer(status="paused")]
    home.scheduler.list.return_value = [
        _scheduled("device0", "Coffee"),
        _scheduled("device2", "Other"),
        _scheduled(None, "Chat"),
        _scheduled("device1", "Wake up", kind="alarm"),
        _scheduled("device1", "Ended", state="fired"),
    ]
    result = await home.query()
    assert result["success"] and result["new_state"] == "active"
    speech = result["speech"]
    assert "Kitchen, Show" in speech and "Hall, Show" in speech and "Coffee" in speech
    assert speech.count("Tea") == 2 and "paused" in speech and "1 minute and 33 seconds" in speech
    assert not any(private in str(result) for private in ("Other", "Chat", "Wake up", "Ended", "local-id"))
    assert result["metadata"]["timer_summary"] == {
        "devices": 2,
        "matched": 3,
        "partial": False,
        "unavailable": [],
        "scheduler_unavailable": False,
    }
    home.scheduler.list.assert_awaited_once_with(area=None, kinds=_helpers.TIMER_KINDS, states={"pending", "paused"})
    assert home.client.call_service.await_count == 2


async def test_same_room_labels_are_distinguishable_and_use_only_selected_devices(home):
    home.timers["timer_list.show0"] = [_timer()]
    home.timers["timer_list.show1"] = [_timer("Outside")]
    home.timers["timer_list.show2"] = [_timer()]
    result = await home.query([home.targets[0], home.targets[2]])
    assert "show0" in result["speech"] and "show2" in result["speech"]
    assert "Outside" not in result["speech"] and "Hall" not in result["speech"]
    assert {c.kwargs["entity_id"] for c in home.client.call_service.await_args_list} == {
        "timer_list.show0",
        "timer_list.show2",
    }


async def test_query_filters_name_original_duration_and_unnamed_kinds(home):
    home.timers["timer_list.show0"] = [_timer("Tea", status="paused", total_duration=900)]
    home.timers["timer_list.show1"] = [_timer("Tea", created_duration=600)]
    home.scheduler.list.return_value = [_scheduled("device0", "Coffee"), _scheduled("device1", "Lights", kind="sleep")]
    result = await home.query(operation="query_timer", name="Tea", timer_duration="00:05:00")
    assert result["success"] and result["new_state"] == "paused"
    assert "Kitchen" in result["speech"] and "Hall" not in result["speech"] and "Coffee" not in result["speech"]
    result = await home.query(operation="query_timer")
    assert "Coffee" in result["speech"] and "Lights" not in result["speech"]
    result = await home.query(operation="query_timer", name="Lights")
    assert "Lights" in result["speech"] and "Tea" not in result["speech"]


@pytest.mark.parametrize("operation", ["cancel_timer", "query_timer"])
async def test_invalid_operation_or_duration_does_not_read(home, operation):
    result = await home.query(operation=operation, timer_duration="unknown")
    assert not result["success"]
    home.scheduler.list.assert_not_awaited()
    home.client.get_entity_registry.assert_not_awaited()


@pytest.mark.parametrize("reason", ["offline", "denied", "bad_data", "exception", "ambiguous"])
async def test_one_unreadable_list_preserves_other_device_and_scheduler_timers(home, reason):
    home.timers["timer_list.show0"] = [_timer("Private")]
    home.timers["timer_list.show1"] = [_timer("Tea")]
    home.scheduler.list.return_value = [_scheduled("device0", "Coffee")]
    if reason == "offline":
        home.states["assist_satellite.show0"] = "unavailable"
    elif reason == "denied":
        home.rules.domain_exclude.add("timer_list")
        home.rules.entity_include.add("timer_list.show1")
    elif reason == "bad_data":
        home.timers["timer_list.show0"].append({})
    elif reason == "ambiguous":
        home.registry.append({"device_id": "device0", "entity_id": "timer_list.duplicate"})
    else:
        del home.states["timer_list.show0"]
    result = await home.query()
    summary = result["metadata"]["timer_summary"]
    assert result["success"] and summary["partial"] and summary["unavailable"] == ["Kitchen, Show"]
    assert "Private" not in str(result) and "Tea" in result["speech"] and "Coffee" in result["speech"]
    if reason != "bad_data":
        home.client.call_service.assert_awaited_once()
    if reason == "denied":
        assert all(c.args != ("timer_list.show0",) for c in home.client.get_state.await_args_list)


async def test_scheduler_only_satellite_and_empty_list(home):
    home.registry[:] = [row for row in home.registry if row["entity_id"] != "timer_list.show0"]
    result = await home.query()
    assert result["success"] and not result["metadata"]["timer_summary"]["partial"]
    assert "No matching" in result["speech"]
    home.client.call_service.assert_awaited_once()
    home.scheduler.list.side_effect = RuntimeError("Private failure")
    result = await home.query()
    assert not result["success"] and result["metadata"]["timer_summary"]["scheduler_unavailable"]
    assert "Private" not in str(result) and "No matching" not in result["speech"]


async def test_bounded_reads_do_not_retry_or_claim_an_empty_house_on_timeout(home, monkeypatch):
    concurrent = peak = 0

    async def hang(*args, **kwargs):
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        try:
            await asyncio.Event().wait()
        finally:
            concurrent -= 1

    monkeypatch.setattr(_multi_read, "_READ_TIMEOUT_S", 0.1)
    home.client.call_service.side_effect = hang
    result = await asyncio.wait_for(home.query(home.targets), timeout=1)
    assert not result["success"] and "No matching" not in result["speech"]
    assert len(result["metadata"]["timer_summary"]["unavailable"]) == len(home.targets)
    assert peak == _multi_read._CONCURRENT_DEVICES and concurrent == 0
    assert home.client.call_service.await_count == peak
