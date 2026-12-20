"""Music groups reach the existing domain decision as visible player relationships."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.actionable import MusicAgent
from app.models.agent import DispatchTask, TaskContext
from app.models.entity_index import EntityIndexEntry

pytestmark = pytest.mark.asyncio

LEADER = "media_player.loft"
FOLLOWER = "media_player.patio"
EXTRA = "media_player.den"
HIDDEN = "media_player.hidden"


def _player(eid, state="idle", members=()):
    return EntityIndexEntry(
        entity_id=eid, domain="media_player", friendly_name=eid.split(".")[1], state=state, group_members=list(members)
    )


@pytest.fixture
def music(monkeypatch):
    client = MagicMock()
    client.cached_entity_platform.return_value = "music_assistant"
    index = MagicMock()
    index.list_entries_async = AsyncMock(return_value=[_player(f"media_player.unused{i}") for i in range(30)])
    monkeypatch.setattr(
        "app.agents.actionable.filter_visible_results",
        AsyncMock(side_effect=lambda _, rows, idx: [row for row in rows if row.entity_id != HIDDEN]),
    )
    return MusicAgent(ha_client=client, entity_index=index)


async def _run(music, description, *actions):
    reply = "\n".join(f"```json\n{json.dumps(action)}\n```" for action in actions) or "Which speakers?"
    music._call_llm = AsyncMock(return_value=reply)
    with patch("app.agents.music_executor.execute_music_action") as execute:
        execute.side_effect = [{"success": True, "entity_id": a["entity_id"], "speech": "OK"} for a in actions]
        await music.handle_task(DispatchTask(description=description))
    music._call_llm.assert_awaited_once()
    assert execute.await_count == len(actions)
    for call, action in zip(execute.await_args_list, actions, strict=True):
        assert {k: call.args[0][k] for k in action} == action
    return music._call_llm.await_args.args[0][0]["content"]


@pytest.mark.parametrize("joining", [True, False], ids=["join", "unjoin"])
async def test_satellite_adds_or_removes_just_the_local_player(music, monkeypatch, joining):
    ha = music._ha_client
    native = "media_player.native"
    ha.cached_entities_for_device.return_value = ("assist_satellite.den", native)
    ha.cached_media_player_sources.side_effect = lambda eid: (native,) if eid == EXTRA else ()
    ha.cached_entity_platform.side_effect = lambda eid: "esphome" if eid == native else "music_assistant"
    small = [LEADER, FOLLOWER]
    large = [LEADER, FOLLOWER, EXTRA]
    before, after = (small, large) if joining else (large, small)
    entries = music._entity_index.list_entries_async.return_value
    entries.extend([_player(eid, "playing", before) if eid in before else _player(eid) for eid in [*large, native]])
    music._entity_index.get_by_id.side_effect = {entry.entity_id: entry for entry in entries}.get
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", AsyncMock(return_value=True))

    async def state(eid):
        members = after if ha.call_service.await_count else before
        return {
            "entity_id": eid,
            "state": "playing" if eid in members else "idle",
            "attributes": {"supported_features": 524288, "group_members": members if eid in members else []},
        }

    ha.get_state = AsyncMock(side_effect=state)
    ha.call_service = AsyncMock(return_value=[])
    description = "Play the music here too" if joining else "Remove this room from the music group"
    service = "join" if joining else "unjoin"
    target = LEADER if joining else EXTRA
    params = {"group_members": [EXTRA]} if joining else {}
    action = {"action": service, "entity_id": target, "parameters": params}
    music._call_llm = AsyncMock(return_value=f"```json\n{json.dumps(action)}\n```")
    result = await music.handle_task(DispatchTask(description=description, context=TaskContext(device_id="den")))

    music._call_llm.assert_awaited_once()
    system = music._call_llm.await_args.args[0][0]["content"]
    assert f"group leader, followers: {FOLLOWER}" in system
    assert f"follows {LEADER}" in system
    assert f"mirror of {native}" in system
    assert "Count a group once" in system
    assert "Do not transfer" in system
    assert "media_player.unused" not in system
    ha.call_service.assert_awaited_once_with("media_player", service, target, params or None)
    assert result.action_executed.entity_id == target
    assert result.action_executed.cacheable is False


async def test_deliberate_idle_group_uses_first_named_player_and_one_action(music):
    music._entity_index.list_entries_async.return_value.extend([_player(LEADER), _player(FOLLOWER), _player(EXTRA)])
    action = {"action": "group_players", "entity_id": LEADER, "parameters": {"group_members": [FOLLOWER, EXTRA]}}
    system = await _run(music, "Group the loft, patio and den", action)
    assert "first named player" in system
    assert "group_players" in system


async def test_dissolve_keeps_idle_followers_visible_and_leader_in_place(music):
    group = [LEADER, FOLLOWER, EXTRA]
    music._entity_index.list_entries_async.return_value.extend([_player(eid, members=group) for eid in group])
    actions = [{"action": "unjoin", "entity_id": eid, "parameters": {}} for eid in group[1:]]
    system = await _run(music, "Dissolve the loft group", *actions)
    assert f"group leader, followers: {FOLLOWER}, {EXTRA}" in system
    assert "one unjoin per departing follower" in system


async def test_remove_named_follower_needs_no_other_action(music):
    group = [LEADER, FOLLOWER]
    music._entity_index.list_entries_async.return_value.extend([_player(eid, members=group) for eid in group])
    action = {"action": "unjoin", "entity_id": FOLLOWER, "parameters": {}}
    system = await _run(music, "Remove the patio from the group", action)
    assert f"follows {LEADER}" in system


async def test_conflicting_group_reports_leave_both_leaders_unresolved(music):
    music._entity_index.list_entries_async.return_value.extend(
        [_player(eid, "playing", [eid, FOLLOWER]) for eid in (LEADER, EXTRA)] + [_player(FOLLOWER, "playing")]
    )
    system = await _run(music, "Dissolve the patio group")
    assert system.count("[Music Assistant, group details unavailable]") == 3
    assert "group leader, followers:" not in system


@pytest.mark.parametrize("group", [[HIDDEN, FOLLOWER], [FOLLOWER, HIDDEN]])
async def test_incomplete_group_discloses_no_other_ids(music, group):
    music._entity_index.list_entries_async.return_value.extend([_player(eid, "playing", group) for eid in group])
    system = await _run(music, "Dissolve the patio group")
    assert "patio (playing) [Music Assistant, group details unavailable]" in system
    assert HIDDEN not in system
    music._ha_client.get_state.assert_not_called()
