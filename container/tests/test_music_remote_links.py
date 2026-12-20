"""Remote speaker links must survive recall without exposing hidden players."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.actionable import MusicAgent
from app.db.repositories.satellite_profile import SatelliteProfileRepository
from app.models.agent import DispatchTask, TaskContext
from app.models.entity_index import EntityIndexEntry
from app.models.satellite_profile import SatelliteProfile

NATIVE = "media_player.remote"
MIRROR = "media_player.aurora"
SECOND = "media_player.second"
SATELLITE = "assist_satellite.remote"
DEVICE = "remote-device"


def _player(entity_id, name):
    return EntityIndexEntry(entity_id=entity_id, domain="media_player", friendly_name=name, state="idle")


@pytest.fixture
def ask(monkeypatch):
    ha = MagicMock()
    ha.cached_music_areas.return_value = {}
    ha.cached_entity_platform.side_effect = lambda eid: "music_assistant" if eid == MIRROR else "esphome"
    ha.get_entity_registry = AsyncMock()
    ha.get_area_registry = AsyncMock()
    ha.get_state = AsyncMock(return_value={"entity_id": MIRROR, "state": "idle", "attributes": {}})
    ha.call_service = AsyncMock(return_value=[{"entity_id": MIRROR, "state": "playing", "attributes": {}}])
    profiles = AsyncMock(return_value={})
    monkeypatch.setattr(SatelliteProfileRepository, "list_all", profiles)
    monkeypatch.setattr(SatelliteProfileRepository, "get", AsyncMock(return_value=SatelliteProfile()))
    index = MagicMock()
    entries = [_player(f"media_player.unused{i}", f"Unused {i}") for i in range(30)]
    entries.extend([_player(NATIVE, "Fern"), _player(SECOND, "Willow"), _player(MIRROR, "Aurora")])
    index.list_entries_async = AsyncMock(return_value=entries)
    index.get_by_id.side_effect = {p.entity_id: p for p in entries}.get
    agent = MusicAgent(ha_client=ha, entity_index=index)

    async def run(*, link, hidden=None, device_entities=(SATELLITE, NATIVE), play=False):
        if link == "manual":
            profiles.return_value = {DEVICE: SatelliteProfile(linked_player=MIRROR)}
        devices = {DEVICE: device_entities, "streamer": (MIRROR,), "den": ("assist_satellite.den",)}
        if link == "conflict":
            devices["other"] = ("assist_satellite.other", SECOND)
            profiles.return_value = {key: SatelliteProfile(linked_player=MIRROR) for key in (DEVICE, "other")}
        ha.cached_entities_for_device.side_effect = devices.get
        sources = {MIRROR: (NATIVE,)} if link == "registry" else {}
        ha.cached_media_player_sources.side_effect = lambda eid: sources.get(eid, ())
        monkeypatch.setattr(
            "app.agents.actionable.filter_visible_results",
            AsyncMock(side_effect=lambda _, rows, idx: [p for p in rows if p.entity_id != hidden]),
        )
        monkeypatch.setattr(
            "app.agents.action_executor.entity_is_visible",
            AsyncMock(side_effect=lambda _, eid, idx: eid != hidden),
        )
        media = {"media_id": "Evening jazz", "media_type": "playlist"}
        action = {"action": "play_media", "entity_id": MIRROR, "parameters": media}
        reply = f"```json\n{json.dumps(action)}\n```" if play else "Which player?"
        agent._call_llm = AsyncMock(return_value=reply)
        speaker = "Aurora" if hidden == NATIVE else "Fern"
        context = TaskContext(area_id="den", device_id="den" if play else None)
        task = DispatchTask(description=f"Play Evening jazz on {speaker}", context=context)

        result = await agent.handle_task(task)

        agent._call_llm.assert_awaited_once()
        ha.get_entity_registry.assert_not_called()
        ha.get_area_registry.assert_not_called()
        if play:
            ha.call_service.assert_awaited_once_with("music_assistant", "play_media", MIRROR, media)
        else:
            assert result.speech == "Which player?"
            ha.call_service.assert_not_called()
            ha.get_state.assert_not_called()
        return agent._call_llm.await_args.args[0][0]["content"]

    return run


@pytest.mark.parametrize("link", ["registry", "manual"])
async def test_named_remote_keeps_its_idle_mirror_and_plays_on_it(ask, link):
    system = await ask(link=link, play=True)

    assert f"{NATIVE} — Fern (idle)" in system
    assert f"{MIRROR} — Aurora (idle)" in system
    assert f"mirror of {NATIVE}" in system
    assert "even when idle or in another room" in system
    assert "media_player.unused" not in system


@pytest.mark.parametrize("link", ["registry", "manual"])
@pytest.mark.parametrize("hidden", [NATIVE, MIRROR])
async def test_remote_links_do_not_reveal_hidden_players(ask, link, hidden):
    system = await ask(link=link, hidden=hidden)

    assert hidden not in system
    assert (MIRROR if hidden == NATIVE else NATIVE) in system
    assert f"mirror of {NATIVE}" not in system


@pytest.mark.parametrize("device_entities", [(SATELLITE, NATIVE, SECOND), (NATIVE,)])
async def test_manual_link_requires_one_native_player_and_a_satellite(ask, device_entities):
    system = await ask(link="manual", device_entities=device_entities)

    assert NATIVE in system
    assert f"mirror of {NATIVE}" not in system
    assert f"mirror of {SECOND}" not in system


async def test_two_satellites_claiming_one_mirror_do_not_pick_a_winner(ask):
    system = await ask(link="conflict")
    assert NATIVE in system
    assert MIRROR not in system


async def test_idle_player_without_link_does_not_survive_keyword_recall(ask):
    system = await ask(link=None)

    assert NATIVE in system
    assert MIRROR not in system
