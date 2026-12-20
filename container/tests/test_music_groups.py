"""Music Assistant group actions validate every player and verify the resulting membership."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from app.agents.action_executor import reset_request_candidate_ids, set_request_candidate_ids
from app.agents.music_executor import execute_music_action

LEADER = "media_player.office"
EXISTING = "media_player.study"
KITCHEN = "media_player.kitchen"
HALL = "media_player.hall"
PLAYERS = (LEADER, EXISTING, KITCHEN, HALL)
GROUPING = 524288


def _states(*group, playing=True):
    """The first player leads the group. Other rooms stay idle and ungrouped."""
    return {
        eid: {
            "entity_id": eid,
            "state": "playing" if playing and eid in group else "idle",
            "attributes": {
                "supported_features": GROUPING,
                "group_members": list(group) if len(group) > 1 and eid in group else [],
            },
        }
        for eid in PLAYERS
    }


@pytest.fixture
def players(monkeypatch):
    entries = {
        eid: SimpleNamespace(entity_id=eid, domain="media_player", friendly_name=eid.split(".")[1].title())
        for eid in PLAYERS
    }
    index = SimpleNamespace(get_by_id=entries.get)
    rooms = SimpleNamespace(
        before=_states(LEADER),
        after=_states(LEADER, KITCHEN),
        hidden=set(),
        recalled=set(PLAYERS),
        platforms=dict.fromkeys(PLAYERS, "music_assistant"),
    )

    async def visible(agent_id, entity_id, entity_index):
        return agent_id == "music-agent" and entity_id not in rooms.hidden

    async def state(entity_id):
        return (rooms.after if ha.call_service.await_count else rooms.before)[entity_id]

    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", visible)
    monkeypatch.setattr("app.agents.music_executor._GROUP_VERIFY_SEC", 0)
    ha = SimpleNamespace(
        cached_entity_platform=rooms.platforms.get,
        get_entity_registry=AsyncMock(return_value=[]),
        get_state=AsyncMock(side_effect=state),
        call_service=AsyncMock(return_value=[]),
    )

    async def execute(action, target, *members, **parameters):
        request = {"action": action, "entity_id": target}
        if members:
            parameters["group_members"] = list(members)
        if parameters:
            request["parameters"] = parameters
        token = set_request_candidate_ids(rooms.recalled)
        try:
            return await execute_music_action(request, ha, index, None, agent_id="music-agent")
        finally:
            reset_request_candidate_ids(token)

    rooms.execute = execute
    rooms.ha = ha
    return rooms


async def test_join_keeps_playback_and_existing_members(players):
    players.before = _states(LEADER, EXISTING)
    players.after = _states(LEADER, EXISTING, KITCHEN, HALL)

    result = await players.execute("join", LEADER, KITCHEN, HALL)

    players.ha.call_service.assert_awaited_once_with("media_player", "join", LEADER, {"group_members": [KITCHEN, HALL]})
    assert result["success"] is True
    assert result["cacheable"] is False


async def test_group_players_can_create_an_idle_group(players):
    players.before = _states()
    players.after = _states(LEADER, KITCHEN, playing=False)

    result = await players.execute("group_players", LEADER, KITCHEN)

    players.ha.call_service.assert_awaited_once_with("media_player", "join", LEADER, {"group_members": [KITCHEN]})
    assert result["success"] is True
    assert result["cacheable"] is False


async def test_unjoin_removes_only_the_selected_follower(players):
    players.before = _states(LEADER, EXISTING, KITCHEN)
    players.after = _states(LEADER, EXISTING)

    result = await players.execute("unjoin", KITCHEN)

    players.ha.call_service.assert_awaited_once_with("media_player", "unjoin", KITCHEN, None)
    assert result["success"] is True
    assert result["cacheable"] is False


@pytest.mark.parametrize("entity_id", [LEADER, HALL])
@pytest.mark.parametrize("problem", ["hidden", "unrecalled", "wrong platform", "missing feature", "unavailable"])
async def test_invalid_leader_or_last_member_prevents_entire_join(players, entity_id, problem):
    if problem == "hidden":
        players.hidden.add(entity_id)
    elif problem == "unrecalled":
        players.recalled.remove(entity_id)
    elif problem == "wrong platform":
        players.platforms[entity_id] = "cast"
    elif problem == "missing feature":
        players.before[entity_id]["attributes"]["supported_features"] = 4
    else:
        players.before[entity_id]["state"] = "unavailable"

    result = await players.execute("join", LEADER, KITCHEN, HALL)

    assert result["success"] is False
    players.ha.call_service.assert_not_awaited()
    if problem in {"hidden", "unrecalled"}:
        assert all(call.args[0] != entity_id for call in players.ha.get_state.await_args_list)


@pytest.mark.parametrize("problem", ["idle leader", "follower as leader", "busy member", "grouped member"])
async def test_join_never_replaces_another_session(players, problem):
    if problem == "idle leader":
        players.before = _states()
    elif problem == "follower as leader":
        players.before = _states(EXISTING, LEADER)
    elif problem == "busy member":
        players.before[KITCHEN]["state"] = "playing"
    else:
        players.before[KITCHEN]["attributes"]["group_members"] = [HALL, KITCHEN]

    assert (await players.execute("join", LEADER, KITCHEN))["success"] is False
    players.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("members", [(), (LEADER,), (KITCHEN, KITCHEN)])
async def test_group_creation_requires_distinct_members(players, members):
    players.before = _states()

    assert (await players.execute("group_players", LEADER, *members))["success"] is False
    players.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("target", [LEADER, HALL])
async def test_unjoin_rejects_leader_and_ungrouped_player(players, target):
    players.before = _states(LEADER, EXISTING)

    assert (await players.execute("unjoin", target))["success"] is False
    players.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("action", ["group_players", "unjoin"])
@pytest.mark.parametrize("problem", ["hidden", "unrecalled"])
async def test_group_edits_require_visible_recalled_followers(players, action, problem):
    if problem == "hidden":
        players.hidden.add(KITCHEN)
    else:
        players.recalled.remove(KITCHEN)

    if action == "group_players":
        players.before = _states()
        result = await players.execute(action, LEADER, KITCHEN)
    else:
        players.before = _states(LEADER, KITCHEN)
        result = await players.execute(action, KITCHEN)

    assert result["success"] is False
    players.ha.call_service.assert_not_awaited()
    assert all(call.args[0] != KITCHEN for call in players.ha.get_state.await_args_list)


@pytest.mark.parametrize("problem", ["missing new member", "missing old member", "playback stopped"])
async def test_join_requires_verified_membership_and_continued_playback(players, problem):
    players.before = _states(LEADER, EXISTING)
    if problem == "missing new member":
        players.after = players.before
    elif problem == "missing old member":
        players.after = _states(LEADER, KITCHEN)
    else:
        players.after = _states(LEADER, EXISTING, KITCHEN, playing=False)

    assert (await players.execute("join", LEADER, KITCHEN))["success"] is False
    players.ha.call_service.assert_awaited_once()


async def test_unjoin_requires_follower_to_leave(players):
    players.before = players.after = _states(LEADER, KITCHEN)

    assert (await players.execute("unjoin", KITCHEN))["success"] is False
    players.ha.call_service.assert_awaited_once()


async def test_join_failure_never_retries_or_claims_success(players):
    players.ha.call_service.side_effect = TimeoutError

    assert (await players.execute("join", LEADER, KITCHEN))["success"] is False
    players.ha.call_service.assert_awaited_once()


MEDIA = {"media_id": "Evening jazz", "media_type": "playlist"}
JOIN = call("media_player", "join", LEADER, {"group_members": [KITCHEN, HALL]})
PLAY = call("music_assistant", "play_media", LEADER, MEDIA)


@pytest.fixture
def multiroom(players):
    players.before = _states()
    players.after = _states(LEADER, KITCHEN, HALL, playing=False)
    players.playing = _states(LEADER, KITCHEN, HALL)
    players.ha.call_service.side_effect = [[], [players.playing[LEADER]]]

    async def state(entity_id):
        stages = (players.before, players.after, players.playing)
        return stages[players.ha.call_service.await_count][entity_id]

    players.ha.get_state.side_effect = state
    return players


async def test_play_media_creates_group_then_plays_once_on_leader(multiroom):
    result = await multiroom.execute("play_media", LEADER, KITCHEN, HALL, **MEDIA)

    assert multiroom.ha.call_service.await_args_list == [JOIN, PLAY]
    assert result["success"] is True
    assert result["cacheable"] is False


@pytest.mark.parametrize("members", [None, [], KITCHEN, [KITCHEN, None], [KITCHEN, KITCHEN], [LEADER]])
async def test_invalid_group_members_never_fall_back_to_single_player(multiroom, members):
    result = await multiroom.execute("play_media", LEADER, group_members=members, **MEDIA)

    assert result["success"] is False
    multiroom.ha.call_service.assert_not_awaited()


async def test_missing_media_id_never_creates_group(multiroom):
    result = await multiroom.execute("play_media", LEADER, KITCHEN, HALL, media_type="playlist")

    assert result["success"] is False
    multiroom.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("entity_id", [LEADER, HALL])
@pytest.mark.parametrize("problem", ["playing", "paused", "grouped", "hidden", "unrecalled", "wrong platform"])
async def test_group_playback_rejects_any_ineligible_room_before_writing(multiroom, entity_id, problem):
    if problem == "hidden":
        multiroom.hidden.add(entity_id)
    elif problem == "unrecalled":
        multiroom.recalled.remove(entity_id)
    elif problem == "wrong platform":
        multiroom.platforms[entity_id] = "cast"
    elif problem == "grouped":
        multiroom.before = _states(entity_id, EXISTING, playing=False)
    else:
        multiroom.before[entity_id]["state"] = problem

    result = await multiroom.execute("play_media", LEADER, KITCHEN, HALL, **MEDIA)

    assert result["success"] is False
    multiroom.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("problem", ["failed", "unverified"])
async def test_group_playback_waits_for_confirmed_group(multiroom, problem):
    if problem == "failed":
        multiroom.ha.call_service.side_effect = TimeoutError
    else:
        multiroom.after = _states(LEADER, KITCHEN, playing=False)

    result = await multiroom.execute("play_media", LEADER, KITCHEN, HALL, **MEDIA)

    assert result["success"] is False
    assert multiroom.ha.call_service.await_args_list == [JOIN]


async def test_failed_playback_reports_existing_group_without_retry_or_rollback(multiroom):
    multiroom.ha.call_service.side_effect = [[], RuntimeError("playback failed")]
    multiroom.playing = multiroom.after

    result = await multiroom.execute("play_media", LEADER, KITCHEN, HALL, **MEDIA)

    assert multiroom.ha.call_service.await_args_list == [JOIN, PLAY]
    assert result["success"] is False
    assert result["cacheable"] is False
    assert "group" in result["speech"].lower()


@pytest.mark.parametrize("problem", ["lost member", "leader idle"])
async def test_playback_rechecks_live_group_after_successful_service_response(multiroom, problem):
    multiroom.playing = _states(LEADER, KITCHEN) if problem == "lost member" else multiroom.after

    result = await multiroom.execute("play_media", LEADER, KITCHEN, HALL, **MEDIA)

    assert multiroom.ha.call_service.await_args_list == [JOIN, PLAY]
    assert result["success"] is False
    assert result["cacheable"] is False
