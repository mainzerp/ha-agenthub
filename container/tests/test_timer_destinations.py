"""Only exact room assignments on visible satellite devices may target timers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.timer_executor import _destinations as destinations
from app.entity import visibility
from app.ha_client.devices import DeviceDirectory, DeviceOrigin
from app.ha_client.websocket import parse_entity_registry_rows


@pytest.fixture
def home(monkeypatch):
    directory = DeviceDirectory()
    directory.replace(
        {"one": DeviceOrigin("Show A", "hall"), "two": DeviceOrigin("Show B", "cafe_id")},
        {"cafe_id": "Café Room", "hall": "Hall"},
    )
    monkeypatch.setattr(destinations, "get_device_directory", lambda: directory)
    rules = visibility._VisibilityRules(domain_include={"assist_satellite"})
    monkeypatch.setattr(visibility, "_get_cached_rules", AsyncMock(return_value=rules))
    rows = [
        {"device_id": "one", "entity_id": "assist_satellite.a"},
        {"device_id": "two", "entity_id": "assist_satellite.b"},
        {"device_id": "three", "entity_id": "assist_satellite.cafe_room"},
        {"device_id": "three", "entity_id": "media_player.three"},
        {"device_id": "one", "entity_id": "timer_list.one"},
    ]
    entries = {
        row["entity_id"]: SimpleNamespace(
            entity_id=row["entity_id"], friendly_name="Café Room", area=None, area_name=None, state="idle"
        )
        for row in rows
    }
    entries["assist_satellite.a"].area = "cafe_id"
    entries["assist_satellite.b"].state = "unavailable"
    index = SimpleNamespace(
        get_by_id=Mock(side_effect=AssertionError), get_by_id_async=AsyncMock(side_effect=entries.get)
    )
    client = SimpleNamespace(get_entity_registry=AsyncMock(side_effect=lambda: parse_entity_registry_rows(rows)))
    return SimpleNamespace(rows=rows, entries=entries, index=index, client=client, rules=rules)


@pytest.mark.parametrize("area", ["Café Room", "  CAFE   room  ", "cafe_room", "cafe_id"])
async def test_exact_area_keeps_both_satellites_including_offline_device(home, area):
    targets = await destinations.timer_destinations(home.client, home.index, area=area)
    assert targets == [
        destinations.TimerDestination("one", "assist_satellite.a", "Show A", "cafe_id", "Café Room"),
        destinations.TimerDestination("two", "assist_satellite.b", "Show B", "cafe_id", "Café Room"),
    ]
    home.client.get_entity_registry.assert_awaited_once()


@pytest.mark.parametrize("area", ["", "  ", "Café", "room", "Show A", "hall", "three"])
async def test_never_select_by_partial_label_name_device_id_or_shadowed_area(home, area):
    assert await destinations.timer_destinations(home.client, home.index, area=area) == []


async def test_all_includes_assigned_and_unassigned_devices_once(home):
    targets = await destinations.timer_destinations(home.client, home.index, area=None)
    assert {t.device_id for t in targets} == {"one", "two", "three"}
    assert len(targets) == 3
    assert next(t for t in targets if t.device_id == "three").area_id is None


async def test_index_area_name_is_available_when_directory_lacks_the_name(home):
    entry = home.entries["assist_satellite.cafe_room"]
    entry.area = "room_42"
    entry.area_name = "Garden"
    targets = await destinations.timer_destinations(home.client, home.index, area="Garden")
    assert targets == [destinations.TimerDestination("three", entry.entity_id, "Café Room", "room_42", "Garden")]


@pytest.mark.parametrize("condition", ["hidden_by", "disabled_by", "denied"])
async def test_visibility_and_registry_exclusions(home, condition):
    if condition == "denied":
        home.rules.domain_exclude.add("assist_satellite")
        home.rules.entity_include.add("assist_satellite.b")
    else:
        home.rows[0][condition] = "user"
    targets = await destinations.timer_destinations(home.client, home.index, area="Café Room")
    assert [t.device_id for t in targets] == ["two"]


@pytest.mark.parametrize("condition", ["stale", "missing_index", "visibility", "ambiguous_link", "areas_unknown"])
async def test_unreliable_discovery_does_not_leave_a_false_single_match(home, condition, monkeypatch):
    if condition == "stale":
        registry = parse_entity_registry_rows(home.rows)
        home.client.cached_entities_for_device = lambda did: None if did == "two" else registry.entities_by_device[did]
    elif condition == "missing_index":
        home.entries.pop("assist_satellite.b")
    elif condition == "visibility":
        monkeypatch.setattr(destinations, "_visible", AsyncMock(side_effect=[True, RuntimeError("failed")]))
    elif condition == "ambiguous_link":
        home.rows.append({"device_id": "two", "entity_id": "assist_satellite.second"})
        home.entries["assist_satellite.second"] = SimpleNamespace(
            entity_id="assist_satellite.second", friendly_name="X"
        )
    else:
        home.index.area_assignments_known = False
    with pytest.raises(RuntimeError):
        await destinations.timer_destinations(home.client, home.index, area="Café Room")
