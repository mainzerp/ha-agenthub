"""Current music questions use one domain decision and fresh metadata from a visible player."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.actionable import MusicAgent
from app.models.agent import DispatchTask, TaskContext
from app.models.entity_index import EntityIndexEntry

pytestmark = pytest.mark.asyncio


def _player(name, area=None, *, state="playing", group=()):
    return EntityIndexEntry(
        entity_id=f"media_player.{name}",
        domain="media_player",
        friendly_name=name,
        state=state,
        area=area,
        area_name=area.title() if area else None,
        group_members=list(group),
    )


@pytest.fixture
def ask(monkeypatch):
    ha = MagicMock()
    ha.cached_music_areas.return_value = {}
    ha.cached_entity_platform.side_effect = lambda eid: "music_assistant" if ".ma_" in eid else "esphome"
    ha.cached_entities_for_device.return_value = ("assist_satellite.den", "media_player.native")
    ha.cached_media_player_sources.side_effect = lambda eid: {
        "media_player.ma_local": ("media_player.native",),
        "media_player.ma_remote": ("media_player.remote",),
        "media_player.ma_other": ("media_player.hidden",),
    }.get(eid, ())
    ha.call_service = AsyncMock()
    index = MagicMock()
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", AsyncMock(return_value=True))
    monkeypatch.setattr(
        "app.agents.actionable.filter_visible_results",
        AsyncMock(side_effect=lambda _, rows, idx: [p for p in rows if p.entity_id != "media_player.hidden"]),
    )
    agent = MusicAgent(ha_client=ha, entity_index=index)

    async def run(players, question, target=None, detail=None, context=None):
        entries = [_player(f"unused{i}", state="idle") for i in range(30)] + players
        index.list_entries_async = AsyncMock(return_value=entries)
        index.get_by_id.side_effect = {p.entity_id: p for p in entries}.get
        ha.get_state = AsyncMock(
            return_value={
                "entity_id": target,
                "state": "playing",
                "attributes": {"media_title": "Winter Rain", "media_artist": "River Band", "volume_level": 0.6},
            }
        )
        action = {"action": "query_music_state", "entity_id": target, "parameters": {"detail": detail}}
        reply = f"```json\n{json.dumps(action)}\n```" if target else "Which room?"
        agent._call_llm = AsyncMock(return_value=reply)
        result = await agent.handle_task(DispatchTask(description=question, context=context or TaskContext()))
        agent._call_llm.assert_awaited_once()
        ha.call_service.assert_not_awaited()
        if target:
            ha.get_state.assert_awaited_once_with(target)
            assert ("Winter Rain" in result.speech) == (detail in {"title", "track"})
            assert ("River Band" in result.speech) == (detail in {"artist", "track"})
            assert "60%" not in result.speech
        else:
            ha.get_state.assert_not_awaited()
            assert result.speech == "Which room?"
        return agent._call_llm.await_args.args[0][0]["content"]

    return run


async def test_local_track_prefers_active_music_assistant_mirror(ask):
    system = await ask(
        [_player("native", "den"), _player("ma_local"), _player("ma_remote", "loft")],
        "What's playing?",
        "media_player.ma_local",
        "track",
        TaskContext(device_id="sat", area_id="den"),
    )
    assert "Music Assistant, linked to listening device, mirror of media_player.native" in system
    assert "prefer one playing session" in system
    assert "media_player.unused" not in system


async def test_remote_title_keeps_visible_mirror_relationships_only(ask):
    system = await ask(
        [_player("ma_remote", "loft"), _player("remote", "loft"), _player("ma_other"), _player("hidden")],
        "What's the song title in the loft?",
        "media_player.ma_remote",
        "title",
        TaskContext(area_id="den"),
    )
    assert "Music Assistant, mirror of media_player.remote" in system
    assert "media_player.hidden" not in system
    assert "another room for an explicit location" in system


async def test_artist_followup_reads_group_leader(ask):
    group = ["media_player.ma_leader", "media_player.ma_local"]
    system = await ask(
        [_player("ma_leader", group=group), _player("ma_local", "den", group=group)],
        "Who sings this?",
        group[0],
        "artist",
        TaskContext(area_id="den", conversation_turns=[{"role": "user", "content": "What's playing in the den?"}]),
    )
    assert f"follows {group[0]}" in system
    assert "query the visible leader" in system
    assert "use the referenced playback from context" in system


async def test_native_player_survives_recall_limit_without_name_match(ask):
    system = await ask([_player("native", "den")], "What's playing?", "media_player.native", "track")
    assert "media_player.native — native (playing) [area: Den]" in system


async def test_ambiguous_sessions_ask_without_reading_or_writing(ask):
    system = await ask([_player("native", "den"), _player("ma_remote", "loft")], "What's playing?")
    assert "ask which room without JSON" in system
    assert "media_player.native" in system and "media_player.ma_remote" in system
