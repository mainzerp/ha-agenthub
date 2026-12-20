"""Music Assistant queue transfers must validate both players and confirm the handoff."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.action_executor import reset_request_candidate_ids, set_request_candidate_ids
from app.agents.music_executor import execute_music_action

SRC = "media_player.office"
DEST = "media_player.kitchen"


@pytest.fixture
def players(monkeypatch):
    entries = {
        eid: SimpleNamespace(entity_id=eid, domain="media_player", friendly_name=name)
        for eid, name in ((SRC, "Office"), (DEST, "Kitchen"))
    }
    index = SimpleNamespace(get_by_id=entries.get)
    before = {SRC: "playing", DEST: "idle"}
    after = {SRC: "idle", DEST: "playing"}
    platforms = dict.fromkeys(entries, "music_assistant")
    hidden = set()

    async def visible(agent_id, entity_id, entity_index):
        return agent_id == "music-agent" and entity_id not in hidden

    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", visible)
    ha = SimpleNamespace(
        cached_entity_platform=platforms.get,
        get_entity_registry=AsyncMock(return_value=[]),
        call_service=AsyncMock(return_value=[{"entity_id": DEST, "state": "playing", "attributes": {}}]),
    )

    async def state(entity_id):
        states = after if ha.call_service.await_count else before
        return {"entity_id": entity_id, "state": states[entity_id], "attributes": {}}

    ha.get_state = AsyncMock(side_effect=state)
    action = {"action": "transfer_queue", "entity_id": DEST, "parameters": {"source_player": SRC}}
    recalled = set(entries)

    async def transfer():
        token = set_request_candidate_ids(recalled)
        try:
            return await execute_music_action(action, ha, index, Mock(), agent_id="music-agent")
        finally:
            reset_request_candidate_ids(token)

    return SimpleNamespace(
        transfer=transfer,
        ha=ha,
        action=action,
        recalled=recalled,
        hidden=hidden,
        entries=entries,
        platforms=platforms,
        before=before,
        after=after,
    )


async def test_transfer_moves_queue_to_destination_once(players):
    result = await players.transfer()

    players.ha.call_service.assert_awaited_once_with(
        "music_assistant", "transfer_queue", DEST, {"source_player": SRC, "auto_play": True}
    )
    assert result["success"] is True
    assert result["entity_id"] == DEST
    assert result["cacheable"] is False


@pytest.mark.parametrize("invalid", ["missing source", "missing destination", "same player"])
async def test_transfer_requires_two_distinct_players(players, invalid):
    if invalid == "missing source":
        players.action["parameters"].clear()
    elif invalid == "missing destination":
        del players.action["entity_id"]
    else:
        players.action["entity_id"] = SRC

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_not_awaited()


@pytest.mark.parametrize("entity_id", [SRC, DEST])
@pytest.mark.parametrize("invalid", ["unrecalled", "hidden", "removed", "wrong platform", "unknown platform"])
async def test_transfer_validates_both_players_before_reading_state(players, entity_id, invalid):
    if invalid == "unrecalled":
        players.recalled.remove(entity_id)
    elif invalid == "hidden":
        players.hidden.add(entity_id)
    elif invalid == "removed":
        del players.entries[entity_id]
    elif invalid == "wrong platform":
        players.platforms[entity_id] = "cast"
    else:
        del players.platforms[entity_id]

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_not_awaited()
    assert all(call.args[0] != entity_id for call in players.ha.get_state.await_args_list)


@pytest.mark.parametrize(
    ("entity_id", "state"),
    [(SRC, "paused"), (SRC, "idle"), (SRC, "unavailable"), (DEST, "unavailable"), (DEST, "unknown"), (DEST, "playing")],
)
async def test_transfer_requires_playing_source_and_available_destination(players, entity_id, state):
    players.before[entity_id] = state

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_not_awaited()


async def test_transfer_refreshes_missing_registry_data(players):
    players.platforms.clear()

    async def refresh():
        players.platforms.update(dict.fromkeys(players.entries, "music_assistant"))
        return [{"entity_id": eid, "platform": platform} for eid, platform in players.platforms.items()]

    players.ha.get_entity_registry.side_effect = refresh

    assert (await players.transfer())["success"] is True
    players.ha.get_entity_registry.assert_awaited_once()
    players.ha.call_service.assert_awaited_once()


async def test_transfer_registry_timeout_makes_no_write(players):
    players.platforms.clear()
    players.ha.get_entity_registry.side_effect = TimeoutError

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_not_awaited()


async def test_transfer_read_failure_makes_no_write(players):
    players.ha.get_state.side_effect = TimeoutError

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_not_awaited()


async def test_transfer_service_failure_is_not_retried(players):
    players.ha.call_service.side_effect = TimeoutError

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_awaited_once()


async def test_transfer_does_not_claim_success_if_source_still_playing(players):
    players.after[SRC] = "playing"

    assert (await players.transfer())["success"] is False
    players.ha.call_service.assert_awaited_once()
