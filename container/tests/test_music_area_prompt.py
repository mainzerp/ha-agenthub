"""Floor and area labels guide one music decision over visible players."""

import json
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from app.agents.actionable import MusicAgent
from app.models.agent import DispatchTask
from app.models.entity_index import EntityIndexEntry

pytestmark = pytest.mark.asyncio


def _player(name, area=None, *, state="idle"):
    return EntityIndexEntry(
        entity_id=f"media_player.{name}",
        domain="media_player",
        friendly_name=name,
        state=state,
        area=area,
        area_name=area.title() if area else None,
    )


@pytest.fixture
def music(monkeypatch):
    ha = MagicMock()
    ha.cached_entity_platform.side_effect = lambda eid: "esphome" if eid.endswith("native") else "music_assistant"
    ha.get_area_registry = AsyncMock()
    index = MagicMock()
    index.list_entries_async = AsyncMock()
    monkeypatch.setattr(
        "app.agents.actionable.filter_visible_results",
        AsyncMock(side_effect=lambda _, rows, idx: [row for row in rows if row.entity_id != "media_player.hidden"]),
    )
    return MusicAgent(ha_client=ha, entity_index=index)


async def _run(music, description, action=None):
    reply = f"```json\n{json.dumps(action)}\n```" if action else "Which rooms?"
    music._call_llm = AsyncMock(return_value=reply)
    with patch("app.agents.music_executor.execute_music_action") as execute:
        if action:
            execute.return_value = {"success": True, "entity_id": action["entity_id"], "speech": "OK"}
        await music.handle_task(DispatchTask(description=description))
    music._call_llm.assert_awaited_once()
    if action:
        execute.assert_awaited_once()
        assert {k: execute.await_args.args[0][k] for k in action} == action
    else:
        execute.assert_not_awaited()
    return music._call_llm.await_args.args[0][0]["content"]


async def test_whole_floor_survives_candidate_limit_and_uses_one_play_media(music):
    rooms = [_player(f"speaker{i}", f"room{i}") for i in range(32)]
    music._entity_index.list_entries_async.return_value = [
        *rooms,
        _player("native", "room0"),
        _player("hidden", "private"),
        _player("elsewhere", "office"),
        _player("unassigned"),
    ]
    music._ha_client.cached_music_areas.return_value = {
        **{p.area: ("Upper level", ()) for p in rooms},
        "office": ("Lower level", ()),
        "private": ("Upper level", ("Private wing",)),
    }
    action = {
        "action": "play_media",
        "entity_id": rooms[0].entity_id,
        "parameters": {"media_id": "jazz", "media_type": "radio", "group_members": [p.entity_id for p in rooms[1:]]},
    }
    system = await _run(music, "Play jazz on the upper level", action)
    assert system.count("floor: Upper level") == len(rooms)
    assert "area: Office, floor: Lower level" in system
    assert "Private wing" not in system and "media_player.hidden" not in system
    assert "media_player.native" not in system and "media_player.unassigned" not in system
    assert "all selected players to be idle and ungrouped" in system
    music._ha_client.get_area_registry.assert_not_awaited()
    music._ha_client.get_state.assert_not_called()


async def test_cold_registry_refreshes_once_and_shares_existing_playback_with_labelled_rooms(music):
    music._entity_index.list_entries_async.return_value = [
        _player("source", "lounge", state="playing"),
        _player("one", "den"),
        _player("two", "patio"),
    ]
    areas = {"den": ("", ("Party rooms",)), "patio": ("Garden", ("Outside", "Party rooms"))}
    music._ha_client.cached_music_areas.side_effect = [None, areas]
    action = {
        "action": "join",
        "entity_id": "media_player.source",
        "parameters": {"group_members": ["media_player.one", "media_player.two"]},
    }
    system = await _run(music, "Play this in the party rooms too", action)
    assert "area: Den, room groups: Party rooms" in system
    assert "area: Patio, floor: Garden, room groups: Outside, Party rooms" in system
    music._ha_client.get_area_registry.assert_awaited_once_with()


@pytest.mark.parametrize("entry", [_player("native", "den"), _player("hidden", "den"), _player("one")])
async def test_no_registry_fetch_without_visible_music_assistant_area(music, entry):
    music._entity_index.list_entries_async.return_value = [entry]
    music._ha_client.cached_music_areas.return_value = None
    await _run(music, "Play jazz upstairs")
    music._ha_client.get_area_registry.assert_not_awaited()


async def test_registry_failure_keeps_room_and_leaves_unknown_floor_unresolved(music):
    music._entity_index.list_entries_async.return_value = [_player("one", "den")]
    music._ha_client.cached_music_areas.return_value = None
    music._ha_client.get_area_registry.side_effect = TimeoutError
    system = await _run(music, "Play jazz upstairs")
    assert "media_player.one — one (idle) [Music Assistant] [area: Den]" in system
    assert "unknown floor or room group" in system
    music._ha_client.get_area_registry.assert_awaited_once_with()


async def test_floor_playback_joins_once_then_plays_once_on_leader(music, monkeypatch):
    ha = music._ha_client
    rooms = [_player("one", "den"), _player("two", "loft"), _player("three", "patio")]
    music._entity_index.list_entries_async.return_value = rooms
    music._entity_index.get_by_id.side_effect = {p.entity_id: p for p in rooms}.get
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", AsyncMock(return_value=True))
    ha.cached_music_areas.return_value = {"den": ("Upper", ()), "loft": ("Upper", ()), "patio": ("Lower", ())}
    leader, follower = rooms[0].entity_id, rooms[1].entity_id
    ha.call_service = AsyncMock(return_value=[])

    async def state(eid):
        members = [leader, follower] if ha.call_service.await_count else []
        return {
            "entity_id": eid,
            "state": "playing" if ha.call_service.await_count == 2 else "idle",
            "attributes": {"supported_features": 524288, "group_members": members},
        }

    ha.get_state = AsyncMock(side_effect=state)
    params = {"media_id": "jazz", "group_members": [follower]}
    action = {"action": "play_media", "entity_id": leader, "parameters": params}
    music._call_llm = AsyncMock(return_value=f"```json\n{json.dumps(action)}\n```")
    result = await music.handle_task(DispatchTask(description="Play jazz on the upper floor"))
    music._call_llm.assert_awaited_once()
    assert ha.call_service.await_args_list == [
        call("media_player", "join", leader, {"group_members": [follower]}),
        call("music_assistant", "play_media", leader, {"media_id": "jazz"}),
    ]
    assert result.action_executed.entity_id == leader
    assert result.action_executed.cacheable is False


async def test_location_labels_are_bounded_untrusted_data(music):
    music._entity_index.list_entries_async.return_value = [_player("one", "den")]
    music._ha_client.cached_music_areas.return_value = {"den": ("X" * 1024, ("Y" * 1024,))}
    system = await _run(music, "Play jazz upstairs")
    assert "floor: XXX" in system and "room groups: YYY" in system
    assert "X" * 1024 not in system and "Y" * 1024 not in system
