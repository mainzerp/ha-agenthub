"""Music transfers use one domain decision over visible playback candidates."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.actionable import MusicAgent
from app.models.agent import DispatchTask, TaskContext
from app.models.entity_index import EntityIndexEntry

pytestmark = pytest.mark.asyncio


def _player(name, state="idle"):
    return EntityIndexEntry(entity_id=f"media_player.{name}", domain="media_player", friendly_name=name, state=state)


@pytest.fixture
def music(monkeypatch):
    client = MagicMock()
    client.cached_entity_platform.side_effect = lambda eid: "esphome" if eid.endswith("native") else "music_assistant"
    client.get_entity_registry = AsyncMock()
    index = MagicMock()
    index.list_entries_async = AsyncMock(
        return_value=[_player(f"unused{i}") for i in range(30)]
        + [_player("loft", "playing"), _player("den"), _player("hidden", "playing")]
    )
    monkeypatch.setattr(
        "app.agents.actionable.filter_visible_results",
        AsyncMock(side_effect=lambda _, rows, idx: [row for row in rows if row.entity_id != "media_player.hidden"]),
    )
    return MusicAgent(ha_client=client, entity_index=index)


async def test_music_transfer_keeps_unnamed_visible_source_and_passes_both_ids(music):
    action = {
        "action": "transfer_queue",
        "entity_id": "media_player.den",
        "parameters": {"source_player": "media_player.loft"},
    }
    music._call_llm = AsyncMock(return_value=f"```json\n{json.dumps(action)}\n```")
    with patch("app.agents.music_executor.execute_music_action") as execute:
        execute.return_value = {"success": True, "entity_id": action["entity_id"], "speech": "OK", "cacheable": False}
        await music.handle_task(DispatchTask(description="Move the music to the den"))
    music._call_llm.assert_awaited_once()
    system = music._call_llm.await_args.args[0][0]["content"]
    assert "moving current music playback" in music.agent_card.description
    assert "transfer_queue" in music._entity_actions
    assert "parameters.source_player" in system
    assert "media_player.loft — loft (playing) [Music Assistant]" in system
    assert "media_player.den — den (idle) [Music Assistant]" in system
    assert "media_player.hidden" not in system and "media_player.unused" not in system
    assert "Satellite context" not in system
    music._ha_client.get_entity_registry.assert_not_awaited()
    execute.assert_awaited_once()
    parsed = execute.await_args.args[0]
    assert {key: parsed[key] for key in action} == action


async def test_music_transfer_shows_all_playing_queues_and_clarifies_without_execution(music):
    music._entity_index.list_entries_async.return_value.extend(
        [_player("deck", "playing"), _player("native", "playing")]
    )
    music._ha_client.cached_entities_for_device.return_value = ("assist_satellite.den", "media_player.native")
    music._ha_client.cached_media_player_sources.side_effect = lambda eid: (
        ("media_player.native",) if eid == "media_player.deck" else ()
    )
    music._call_llm = AsyncMock(return_value="Which music should I move?")
    with (
        patch("app.agents.playback_defaults.SatelliteProfileRepository.get"),
        patch("app.agents.music_executor.execute_music_action") as execute,
    ):
        await music.handle_task(DispatchTask(description="Bring my music here", context=TaskContext(device_id="den")))
    music._call_llm.assert_awaited_once()
    system = music._call_llm.await_args.args[0][0]["content"]
    assert "media_player.loft — loft (playing) [Music Assistant]" in system
    assert (
        "media_player.deck — deck (playing) [Music Assistant, linked to listening device, mirror of media_player.native]"
        in system
    )
    assert "media_player.native — native (playing) [listening device]" in system
    assert "exactly one playing Music Assistant player" in system
    execute.assert_not_awaited()


async def test_satellite_moves_unnamed_remote_queue_here_once(music, monkeypatch):
    src, dest = "media_player.loft", "media_player.den"
    ha = music._ha_client
    ha.cached_entities_for_device.return_value = ("assist_satellite.den", "media_player.native")
    ha.cached_media_player_sources.side_effect = lambda eid: ("media_player.native",) if eid == dest else ()
    entries = music._entity_index.list_entries_async.return_value
    entries.append(_player("native"))
    music._entity_index.get_by_id.side_effect = {entry.entity_id: entry for entry in entries}.get
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", AsyncMock(return_value=True))
    ha.call_service = AsyncMock(return_value=[{"entity_id": dest, "state": "playing", "attributes": {}}])

    async def state(entity_id):
        states = {src: "idle", dest: "playing"} if ha.call_service.await_count else {src: "playing", dest: "idle"}
        return {"entity_id": entity_id, "state": states[entity_id], "attributes": {}}

    ha.get_state = AsyncMock(side_effect=state)
    action = {"action": "transfer_queue", "entity_id": dest, "parameters": {"source_player": src}}
    music._call_llm = AsyncMock(return_value=f"```json\n{json.dumps(action)}\n```")
    task = DispatchTask(description="Move the music here", context=TaskContext(device_id="den", area_id="den"))
    result = await music.handle_task(task)

    music._call_llm.assert_awaited_once()
    system = music._call_llm.await_args.args[0][0]["content"]
    assert f"{src} — loft (playing) [Music Assistant]" in system
    assert f"{dest} — den (idle) [Music Assistant, linked to listening device, mirror of media_player.native]" in system
    ha.call_service.assert_awaited_once_with(
        "music_assistant", "transfer_queue", dest, {"source_player": src, "auto_play": True}
    )
    assert result.action_executed.entity_id == dest
    assert result.action_executed.cacheable is False
