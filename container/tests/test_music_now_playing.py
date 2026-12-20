"""Focused music questions must use fresh metadata from the selected visible player."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from app.agents.action_executor import reset_request_candidate_ids, set_request_candidate_ids
from app.agents.music_executor import execute_music_action

PLAYER = "media_player.office"
TITLE = "Blue Hour"
ARTIST = "North Shore"
ALBUM = "Second Light"


@pytest.fixture
def player(monkeypatch):
    entry = SimpleNamespace(entity_id=PLAYER, friendly_name="Office", domain="media_player")
    index = SimpleNamespace(get_by_id={PLAYER: entry}.get)
    attrs = {
        "friendly_name": "Office",
        "media_title": TITLE,
        "media_artist": ARTIST,
        "media_album": ALBUM,
        "volume_level": 0.53,
        "shuffle": True,
        "source": "Local library",
    }
    state = {"entity_id": PLAYER, "state": "playing", "attributes": attrs}
    ha = SimpleNamespace(get_state=AsyncMock(return_value=state), call_service=AsyncMock())
    room = SimpleNamespace(ha=ha, state=state, attrs=attrs, recalled={PLAYER}, hidden=False)

    async def visible(agent_id, entity_id, entity_index):
        return agent_id == "music-agent" and entity_id == PLAYER and not room.hidden

    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", visible)

    async def query(detail="track", **target):
        action = {"action": "query_music_state", **(target or {"entity_id": PLAYER})}
        if detail:
            action["parameters"] = {"detail": detail}
        token = set_request_candidate_ids(room.recalled)
        try:
            return await execute_music_action(action, ha, index, None, agent_id="music-agent")
        finally:
            reset_request_candidate_ids(token)

    room.query = query
    yield room
    ha.call_service.assert_not_called()


@pytest.mark.parametrize("detail", ["track", "artist", "title"])
@pytest.mark.parametrize("state", ["playing", "paused"])
async def test_focused_query_only_speaks_requested_metadata(player, detail, state):
    player.state["state"] = state

    result = await player.query(detail)

    player.ha.get_state.assert_awaited_once_with(PLAYER)
    assert result["success"] is True
    assert result["cacheable"] is False
    speech = result["speech"]
    assert (TITLE in speech) == (detail != "artist")
    assert (ARTIST in speech) == (detail != "title")
    assert ("paused" in speech.lower()) == (state == "paused")
    assert ALBUM not in speech and "Local library" not in speech
    assert "volume" not in speech.lower() and "shuffle" not in speech.lower() and "53%" not in speech


@pytest.mark.parametrize("state", ["idle", "off", "unavailable", "unknown"])
@pytest.mark.parametrize("detail", ["track", "artist", "title"])
async def test_focused_query_omits_stale_metadata(player, state, detail):
    player.state["state"] = state

    result = await player.query(detail)

    assert result["cacheable"] is False
    assert result["speech"].strip()
    assert all(value not in result["speech"] for value in (TITLE, ARTIST, ALBUM))


@pytest.mark.parametrize("detail", ["artist", "title"])
@pytest.mark.parametrize("invalid", [None, "  ", ["bad list"], {"name": "bad object"}, 12345])
async def test_missing_field_is_explicit_and_never_substituted(player, detail, invalid):
    player.attrs[f"media_{detail}"] = invalid

    result = await player.query(detail)

    speech = result["speech"].lower()
    assert detail in speech and "unknown" in speech
    assert all(text not in speech for text in (TITLE.lower(), ARTIST.lower(), "bad", "12345", "none"))
    assert result["cacheable"] is False


@pytest.mark.parametrize(("missing", "available"), [("media_artist", TITLE), ("media_title", ARTIST)])
async def test_track_speaks_the_available_field(player, missing, available):
    del player.attrs[missing]

    result = await player.query()

    assert available in result["speech"]
    assert ALBUM not in result["speech"]


async def test_track_with_no_metadata_reports_missing_information(player):
    player.attrs.update(media_title=" ", media_artist=None)

    result = await player.query()

    assert any(word in result["speech"].lower() for word in ("track", "title", "song", "metadata"))
    assert ALBUM not in result["speech"]


@pytest.mark.parametrize("problem", ["no id", "unrecalled", "hidden", "other id"])
async def test_focused_read_requires_visible_candidate_without_name_fallback(player, problem):
    target = {"entity": "Office", "entity_id": PLAYER}
    if problem == "no id":
        del target["entity_id"]
    elif problem == "unrecalled":
        player.recalled.clear()
    elif problem == "hidden":
        player.hidden = True
    else:
        target["entity_id"] = "media_player.elsewhere"

    result = await player.query(**target)

    assert result["success"] is False
    player.ha.get_state.assert_not_awaited()


async def test_track_is_read_again_after_song_changes(player):
    first = await player.query()
    player.attrs.update(media_title="Daybreak", media_artist="The Hills")
    second = await player.query()

    assert player.ha.get_state.await_args_list == [call(PLAYER), call(PLAYER)]
    assert first["cacheable"] is second["cacheable"] is False
    assert TITLE in first["speech"] and ARTIST in first["speech"]
    assert "Daybreak" in second["speech"] and "The Hills" in second["speech"]
    assert TITLE not in second["speech"] and ARTIST not in second["speech"]


async def test_long_multiline_title_stays_bounded_and_on_one_line(player):
    short = await player.query("title")
    surrounding_length = len(short["speech"]) - len(TITLE)
    player.attrs["media_title"] = "Blue\r\nHour\n" + "x" * 800

    result = await player.query("title")

    speech = result["speech"]
    assert "Blue" in speech and "Hour" in speech
    assert len(speech.splitlines()) == 1
    assert len(speech) <= 500 + surrounding_length


async def test_track_ignores_invalid_volume(player):
    player.attrs["volume_level"] = "invalid"

    result = await player.query()

    assert result["success"] is True
    assert TITLE in result["speech"] and ARTIST in result["speech"]
    assert "invalid" not in result["speech"]


async def test_general_player_query_preserves_full_status(player):
    result = await player.query(detail=None)

    assert result["success"] is True
    assert all(text in result["speech"] for text in (TITLE, ARTIST, ALBUM, "volume 53%", "shuffle on", "Local library"))
