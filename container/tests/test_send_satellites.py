"""Send-agent satellite inventory tests."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import send_satellites
from app.agents.send_satellites import SendSatellite, list_send_satellites, revalidate_send_satellites

pytestmark = pytest.mark.asyncio


def _entry(slug, state="idle", features=1):
    return SimpleNamespace(
        entity_id=f"assist_satellite.{slug}",
        friendly_name="Speaker",
        device_name="Show",
        aliases=["Speaker", "Show", "Counter"],
        area="kitchen",
        area_name="Kitchen",
        state=state,
        supported_features=features,
    )


@pytest.fixture
def visible(monkeypatch):
    filter_entries = AsyncMock(side_effect=lambda agent, entries, index: entries)
    monkeypatch.setattr(send_satellites, "filter_visible_results", filter_entries)
    return filter_entries


async def test_filters_before_device_lookup_and_checks_origin_by_registry_only(visible):
    first, second, hidden = _entry("first"), _entry("second"), _entry("hidden")
    player = SimpleNamespace(entity_id="media_player.show")
    entries = [first, second, hidden, player, _entry("bad'id"), second]
    index = SimpleNamespace(list_entries_async=AsyncMock(return_value=entries))
    visible.side_effect = None
    visible.return_value = [first, second, second]
    lookup = Mock(side_effect={first.entity_id: "device-a", second.entity_id: "device-b"}.get)
    ha = SimpleNamespace(cached_device_id_for_entity=lookup, render_template=AsyncMock())
    targets = await list_send_satellites(index, ha, "device-b")
    index.list_entries_async.assert_awaited_once_with(domains={"assist_satellite"})
    visible.assert_awaited_once_with("send-agent", [first, second, hidden, second], index)
    assert lookup.call_count == 2
    ha.render_template.assert_not_awaited()
    assert targets == [
        SendSatellite(first.entity_id, "Speaker", "Kitchen", ("Show", "Counter"), False, True),
        SendSatellite(second.entity_id, "Speaker", "Kitchen", ("Show", "Counter"), True, True),
    ]


async def test_visible_but_unusable_targets_remain_in_inventory_without_origin_lookups(visible):
    entries = [_entry("offline", state="unavailable"), _entry("unsupported", features=0), _entry("ready")]
    index = SimpleNamespace(list_entries_async=AsyncMock(return_value=entries))
    ha = SimpleNamespace(cached_device_id_for_entity=Mock())
    targets = await list_send_satellites(index, ha, None)
    assert [t.available for t in targets] == [False, False, True]
    assert not any(t.is_origin for t in targets)
    ha.cached_device_id_for_entity.assert_not_called()


async def test_registry_cache_miss_uses_device_id_without_guessing_from_room(visible):
    entries = [_entry("unknown"), _entry("first")]
    index = SimpleNamespace(list_entries_async=AsyncMock(return_value=entries))
    ha = SimpleNamespace(render_template=AsyncMock(side_effect=[TimeoutError(), "device-a"]))
    targets = await list_send_satellites(index, ha, "device-a")
    assert [t.is_origin for t in targets] == [False, True]


async def test_missing_index_never_scans_ha():
    assert await list_send_satellites(None, None, "device-a") == []


async def test_revalidate_accepts_only_unchanged_visible_available_exact_ids(visible, monkeypatch):
    entries = [_entry(slug) for slug in ("keep", "moved", "renamed", "alias", "offline", "origin", "hidden", "new")]
    by_id = {entry.entity_id: entry for entry in entries}
    index = SimpleNamespace(
        list_entries_async=AsyncMock(return_value=entries),
        get_by_id=by_id.get,
        get_by_id_async=AsyncMock(side_effect=by_id.get),
    )
    lookup = Mock(return_value="other")
    ha = SimpleNamespace(cached_device_id_for_entity=lookup)
    selected = await list_send_satellites(index, ha, "this")
    entries[1].area_name = "Hallway"
    entries[2].friendly_name = "Different"
    entries[3].aliases = ["Updated"]
    entries[4].state = "unavailable"
    lookup.side_effect = lambda eid: "this" if eid == entries[5].entity_id else "other"
    check = AsyncMock(side_effect=lambda agent, eid, index: eid != entries[6].entity_id)
    monkeypatch.setattr("app.entity.deterministic_resolver.entity_is_visible", check)
    audience = await revalidate_send_satellites(index, ha, "this", [*selected[:-1], selected[0]])
    assert audience == [selected[0]]
    assert visible.await_count == 2
    assert check.await_count == 2
    check.assert_any_await("send-agent", entries[0].entity_id, index)
    check.assert_any_await("send-agent", entries[6].entity_id, index)


async def test_revalidation_never_redirects_or_readds_recovered_device(visible, monkeypatch):
    entries = [_entry("first"), _entry("offline", state="unavailable")]
    index = SimpleNamespace(list_entries_async=AsyncMock(return_value=entries))
    selected = await list_send_satellites(index, None, None)
    entries[1].state = "idle"
    resolver = AsyncMock(return_value={"entity_id": "assist_satellite.somewhere_else"})
    monkeypatch.setattr(send_satellites, "resolve_entity_deterministic_first", resolver)
    assert await revalidate_send_satellites(index, None, None, selected) == []
    resolver.assert_awaited_once()
