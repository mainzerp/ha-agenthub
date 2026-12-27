"""Playback requests that must stop before writing or avoid replaying derived commands."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.agents import media_executor as media
from app.agents import music_executor as music

_LEADER = "media_player.hall"
_OTHER = "media_player.office"
_CAST = "media_player.hall_cast"
_VIDEO = {"media_content_id": "/local/clip", "media_content_type": "video"}
_GROUP = 524288


def _state(state="idle", **attrs):
    return {"state": state, "attributes": attrs}


@pytest.fixture
def players(monkeypatch):
    entries = {
        eid: SimpleNamespace(entity_id=eid, domain="media_player", friendly_name=eid.split(".")[1].title())
        for eid in (_LEADER, _OTHER, _CAST)
    }
    index = SimpleNamespace(get_by_id=entries.get)
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", AsyncMock(return_value=True))
    ha = SimpleNamespace(
        get_state=AsyncMock(return_value=_state()),
        get_states=AsyncMock(),
        call_service=AsyncMock(),
        cached_entity_platform=Mock(return_value="music_assistant"),
        get_media_player_identities=AsyncMock(return_value={}),
    )
    verify = AsyncMock(return_value={"success": True, "observed_state": "playing", "verified": True})
    monkeypatch.setattr(media, "call_service_with_verification", verify)
    monkeypatch.setattr(music, "call_service_with_verification", verify)

    async def execute(kind, action, params=None):
        dispatch = music.execute_music_action if kind == "music" else media.execute_media_action
        request = {"action": action, "entity_id": _LEADER, "parameters": params or {}}
        return await dispatch(request, ha, index, None, agent_id=f"{kind}-agent")

    return SimpleNamespace(ha=ha, index=index, execute=execute, verify=verify)


@pytest.mark.parametrize(("kind", "action"), [("music", "volume_set"), ("media", "set_volume")])
@pytest.mark.parametrize(("current", "delta", "expected"), [(0.95, 0.12, 1.0), (0.03, -0.1, 0.0), (0.351, 0.2, 0.55)])
async def test_relative_volume_uses_fresh_level_and_cannot_replay_absolute_target(
    players, kind, action, current, delta, expected
):
    players.ha.get_state.return_value = _state("playing", volume_level=current, supported_features=4)
    result = await players.execute(kind, action, {"volume_delta": delta})
    assert result["success"] and result["cacheable"] is False
    assert result["executed_command"] == {
        "domain": "media_player",
        "service": "volume_set",
        "entity_id": _LEADER,
        "service_data": {"volume_level": expected},
    }
    assert players.verify.await_args.kwargs["service_data"] == {"volume_level": expected}


@pytest.mark.parametrize(("kind", "action"), [("music", "volume_set"), ("media", "set_volume")])
@pytest.mark.parametrize(
    ("params", "attrs"),
    [
        ({"volume_level": 101}, {}),
        ({"volume_level": -1}, {}),
        ({"volume_delta": 0.1}, {"volume_level": False}),
        ({"volume_delta": 0.1}, {}),
        ({"volume_level": 10}, {"supported_features": 512}),
    ],
)
async def test_invalid_or_unavailable_volume_never_sends_a_command(players, kind, action, params, attrs):
    players.ha.get_state.return_value = _state(**attrs)
    result = await players.execute(kind, action, params)
    assert not result["success"] and result["cacheable"] is False
    players.verify.assert_not_awaited()


@pytest.mark.parametrize("kind", ["media", "music"])
async def test_absent_player_state_and_failed_listing_cannot_confirm_playback(players, kind):
    players.ha.get_state.return_value = None
    players.ha.get_states.side_effect = OSError("internal failure")
    state = await players.execute(kind, f"query_{kind}_state")
    listing = await players.execute(kind, f"list_{kind}_players")
    assert not state["success"] and state["entity_id"] == _LEADER
    assert not listing["success"] and "internal failure" not in listing["speech"]
    players.verify.assert_not_awaited()


async def test_player_report_includes_app_type_and_muting(players):
    players.ha.get_state.return_value = _state(
        "playing", media_content_type="video", app_name="Theater", is_volume_muted=True
    )
    response = await players.execute("media", "query_media_state")
    assert response["success"]
    assert all(text in response["speech"] for text in ("Theater", "video", "muted"))


async def test_search_forwards_artist_and_album_and_handles_varied_ha_responses(players):
    params = {"name": "Test", "artist": "Example", "album": "Demo"}
    players.ha.call_service.side_effect = [
        {"tracks": [{"title": "First"}, "Second"]},
        "invalid",
        OSError("private detail"),
    ]
    found = await players.execute("music", "search", params)
    assert "1. First" in found["speech"] and "2. Second" in found["speech"]
    players.ha.call_service.assert_awaited_once_with("music_assistant", "search", _LEADER, params, return_response=True)
    empty = await players.execute("music", "search", params)
    assert "No results" in empty["speech"]
    failed = await players.execute("music", "search", params)
    assert not failed["success"] and not failed["cacheable"] and "private detail" not in failed["speech"]
    players.verify.assert_not_awaited()


async def test_track_lookup_and_queue_transfer_require_access_to_the_requested_player(players, monkeypatch):
    query = {"action": "query_music_state", "entity_id": _LEADER, "parameters": {"detail": "artist"}}
    transfer = {"action": "transfer_queue", "entity_id": _LEADER, "parameters": {"source_player": _OTHER}}
    for action in (query, transfer):
        result = await music.execute_music_action(action, players.ha, None, None)
        assert not result["success"]
    monkeypatch.setattr(
        music, "resolve_and_validate_entity", AsyncMock(return_value={"entity_id": _OTHER, "not_found_result": None})
    )
    mismatch = await players.execute("music", "query_music_state", {"detail": "artist"})
    assert not mismatch["success"]
    players.ha.get_state.assert_not_awaited()
    players.verify.assert_not_awaited()


async def test_transfer_timeout_keeps_both_roles_explicit_and_never_retries(players):
    players.ha.get_state.side_effect = lambda eid: _state("playing" if eid == _OTHER else "idle")
    players.verify.side_effect = TimeoutError
    result = await players.execute("music", "transfer_queue", {"source_player": _OTHER})
    assert not result["success"] and not result["cacheable"] and "not confirmed" in result["speech"]
    players.verify.assert_awaited_once_with(
        players.ha,
        "music_assistant",
        "transfer_queue",
        _LEADER,
        service_data={"source_player": _OTHER, "auto_play": True},
        expected_state="playing",
        previous_state="idle",
    )


async def test_no_readable_state_after_stalled_playback_cannot_confirm_it(players, monkeypatch):
    monkeypatch.setattr(music, "_PLAY_MEDIA_GRACE_SEC", 0)
    players.ha.get_state.side_effect = OSError("unavailable")
    players.verify.side_effect = TimeoutError
    result = await players.execute("music", "play_media", {"media_id": "test-source"})
    assert not result["success"] and not result["cacheable"]
    players.verify.assert_awaited_once()


@pytest.mark.parametrize("stage", ["invalid_enqueue", "join", "play"])
async def test_group_start_never_plays_after_unconfirmed_join_and_reports_timeout(players, stage):
    def current(_):
        return _state(group_members=[_LEADER, _OTHER] if players.verify.await_count else [], supported_features=_GROUP)

    players.ha.get_state.side_effect = current
    players.verify.side_effect = [{"success": True}, TimeoutError()] if stage == "play" else [TimeoutError()]
    result = await players.execute(
        "music",
        "play_media",
        {
            "media_id": "test-source",
            "group_members": [_OTHER],
            "enqueue": "add" if stage == "invalid_enqueue" else "play",
        },
    )
    assert not result["success"] and not result["cacheable"]
    expected = {"invalid_enqueue": [], "join": ["join"], "play": ["join", "play_media"]}
    assert [c.args[2] for c in players.verify.await_args_list] == expected[stage]
    if stage == "play":
        assert "created the group" in result["speech"]


async def test_group_verification_retries_a_missing_feature_snapshot_only_on_leader(players):
    players.ha.get_state.side_effect = [
        {"state": "playing"},
        _state("playing", group_members=[_LEADER, _OTHER], supported_features=_GROUP),
    ]
    observed = await music._verify_group_change(players.ha, _LEADER, {_LEADER, _OTHER}, keep_playing=True)
    assert observed == "playing"
    assert players.ha.get_state.await_args_list == [call(_LEADER), call(_LEADER)]


@pytest.mark.parametrize("candidate", [None, "camera.entry"])
async def test_unknown_or_fuzzy_content_without_type_cannot_start_a_camera(players, monkeypatch, candidate):
    resolved = {"entity_id": candidate, "resolution": {"metadata": {"resolution_path": "hybrid"}}}
    monkeypatch.setattr(media, "resolve_and_validate_entity", AsyncMock(return_value=resolved))
    result = await media._play_media_on_player(
        {"action": "play_media", "parameters": {"media_content_id": "Entry"}},
        players.ha,
        players.index,
        "media-agent",
        target_id=_LEADER,
        target_name="Hall",
        target_state_resp=_state(),
    )
    assert result["metadata"]["refusal_reason"] == "content_type_missing"
    players.verify.assert_not_awaited()


@pytest.mark.parametrize("reason", ["camera_unavailable", "camera_ambiguous"])
async def test_inaccessible_camera_never_powers_up_the_screen(players, monkeypatch, reason):
    camera = (
        {"entity_id": "camera.entry", "friendly_name": "Entry"}
        if reason == "camera_unavailable"
        else {"entity_id": None, "resolution": {"metadata": {"resolution_path": "name_ambiguous"}}}
    )
    resolver = AsyncMock(
        side_effect=[{"entity_id": _LEADER, "friendly_name": "Hall", "not_found_result": None}, camera]
    )
    monkeypatch.setattr(media, "resolve_and_validate_entity", resolver)
    players.ha.get_state.side_effect = [_state("off"), _state("unavailable")]
    result = await players.execute("media", "play_camera", {"camera": "Entry"})
    assert result["metadata"]["refusal_reason"] == reason
    assert result.get("voice_followup", False) == (reason == "camera_ambiguous")
    players.verify.assert_not_awaited()


@pytest.mark.parametrize(
    ("features", "approval", "reason"),
    [
        (512, None, "target_off_no_turn_on"),
        (640, None, "target_turn_on_failed"),
        (640, "pending", "target_turn_on_held"),
    ],
)
async def test_playback_does_not_follow_denied_or_unsupported_power_on(players, features, approval, reason):
    players.ha.get_state.return_value = _state("off", supported_features=features)
    players.verify.return_value = {"success": False, "approval": approval}
    result = await players.execute("media", "play_media", _VIDEO)
    assert result["metadata"]["refusal_reason"] == reason
    assert [c.args[2] for c in players.verify.await_args_list] == (["turn_on"] if features == 640 else [])


async def test_playback_that_depends_on_power_on_is_not_replayed(players):
    players.ha.get_state.return_value = _state("off", supported_features=640)
    players.verify.side_effect = [
        {"success": True, "observed_state": "idle"},
        {"success": True, "observed_state": "playing", "verified": True},
    ]
    result = await players.execute("media", "play_media", _VIDEO)
    assert result["success"] and result["cacheable"] is False
    assert [c.args[2] for c in players.verify.await_args_list] == ["turn_on", "play_media"]


@pytest.fixture
def casting(players, monkeypatch):
    identity = {"manufacturer": "Example", "model": "TV", "name": "Hall"}
    players.ha.get_media_player_identities.return_value = {_LEADER: identity, _CAST: {**identity, "platform": "cast"}}
    players.setting = AsyncMock(return_value=None)
    monkeypatch.setattr(media.SettingsRepository, "get_value", players.setting)
    monkeypatch.setattr(media, "entity_is_visible", AsyncMock(return_value=True))
    players.index.get_by_id_async = AsyncMock(return_value=object())
    return players


@pytest.mark.parametrize("where", ["settings", "registry", "index"])
async def test_stream_discovery_propagates_cancellation(casting, where):
    lookup = {
        "settings": casting.setting,
        "registry": casting.ha.get_media_player_identities,
        "index": casting.index.get_by_id_async,
    }[where]
    lookup.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await media._select_stream_target(
            casting.ha, casting.index, "media-agent", target_id=_LEADER, target_state_resp=_state()
        )
    casting.verify.assert_not_awaited()


@pytest.mark.parametrize("where", ["missing_index", "missing_state", "missing_feature"])
async def test_unusable_cast_twins_are_never_selected(casting, where):
    if where == "missing_index":
        casting.index.get_by_id_async.side_effect = OSError("index unavailable")
    casting.ha.get_state.return_value = None if where == "missing_state" else _state(supported_features=4)
    target = await media._select_stream_target(
        casting.ha, casting.index, "media-agent", target_id=_LEADER, target_state_resp=_state()
    )
    assert target.entity_id == _LEADER and not target.substitute
    if where == "missing_index":
        casting.ha.get_state.assert_not_awaited()


async def test_substitute_player_failure_keeps_original_and_substitute_ids(casting):
    casting.ha.get_state.side_effect = [_state("idle"), _state("idle")]
    casting.verify.return_value = {"success": False, "outcome": "mismatch", "observed_state": "idle"}
    result = await casting.execute("media", "play_media", _VIDEO)
    assert not result["success"] and not result["cacheable"]
    substitution = result["metadata"]["stream_target_substituted"]
    assert substitution["original_entity_id"] == _LEADER and substitution["substitute_entity_id"] == _CAST
    assert casting.verify.await_args.args[3] == _CAST
