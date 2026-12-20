"""The domain LLM selects a visible device from annotated satellite candidates."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.actionable import LightAgent, MediaAgent, MusicAgent
from app.agents.playback_defaults import request_playback, satellite_playback_defaults
from app.db.repositories.satellite_profile import SatelliteProfileRepository
from app.models.agent import DispatchTask, TaskContext
from app.models.entity_index import EntityIndexEntry
from app.models.satellite_profile import SatelliteProfile

pytestmark = pytest.mark.asyncio


def _player(name, area="hall", state="idle"):
    return EntityIndexEntry(
        entity_id=f"media_player.{name}", domain="media_player", friendly_name=name, area=area, state=state
    )


def _task(description, device="left"):
    return DispatchTask(description=description, context=TaskContext(device_id=device, area_id="hall"))


@pytest.fixture(autouse=True)
def profiles(monkeypatch):
    """Stored satellite profiles by device_id, served without a database."""
    stored: dict[str, SatelliteProfile] = {}

    async def get(device_id):
        return stored.get(device_id, SatelliteProfile())

    monkeypatch.setattr(SatelliteProfileRepository, "get", get)
    return stored


@pytest.fixture
def setup_agent(monkeypatch):
    client = MagicMock()
    client.cached_entities_for_device.side_effect = lambda device: (
        f"assist_satellite.{device}",
        f"media_player.{device}",
        f"number.{device}_voice",
    )
    client.cached_is_assistant_volume.side_effect = lambda eid: eid.endswith("_voice")
    client.cached_entity_platform.side_effect = lambda eid: "music_assistant" if ".ma_" in eid else "esphome"
    client.cached_media_player_sources.side_effect = lambda eid: {
        "media_player.ma_left": ("media_player.left",),
        "media_player.ma_right": ("media_player.right",),
    }.get(eid, ())
    client.get_entity_registry = AsyncMock()
    client.get_state = AsyncMock(return_value={"state": "40", "attributes": {"min": 0, "max": 100, "step": 1}})
    index = MagicMock()
    index.get_by_id_async = AsyncMock(side_effect=lambda eid: EntityIndexEntry(entity_id=eid, domain="number"))
    monkeypatch.setattr("app.agents.playback_defaults.entity_is_visible", AsyncMock(return_value=True))
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", AsyncMock(return_value=True))
    monkeypatch.setattr(
        "app.agents.actionable.filter_visible_results", AsyncMock(side_effect=lambda _, rows, idx: rows)
    )

    def build(cls=MediaAgent, entries=None):
        index.list_entries_async = AsyncMock(
            return_value=entries or [_player("left"), _player("right"), _player("tv", state="playing")]
        )
        return cls(ha_client=client, entity_index=index)

    return build


async def test_two_satellites_keep_separate_voice_controls(setup_agent):
    agent = setup_agent()
    both_ready = asyncio.Barrier(2)

    async def llm(messages, **kwargs):
        system = messages[0]["content"]
        assert "media_player.tv — tv (playing) [in this room]" in system
        device = "left" if "number.left_voice" in system else "right"
        assert f"number.{device}_voice" in system
        assert f"media_player.{device} — {device} (idle) [listening device, in this room]" in system
        assert ("number.left_voice" in system) != ("number.right_voice" in system)
        assert "Distinguish a request to change your own speaking volume" in system
        await both_ready.wait()
        return json.dumps({"action": "volume_up", "entity_id": f"number.{device}_voice"})

    agent._call_llm = llm
    with patch("app.agents.assistant_volume.call_service_with_verification") as verify:
        verify.return_value = {"success": True, "verified": True, "observed_state": "50"}
        results = await asyncio.wait_for(
            asyncio.gather(*(agent.handle_task(_task("make yourself louder", device)) for device in ("left", "right"))),
            timeout=5,
        )
        assert [r.action_executed.entity_id for r in results] == ["number.left_voice", "number.right_voice"]
        assert all(not r.action_executed.cacheable for r in results)
        assert {call.args[3] for call in verify.await_args_list} == {"number.left_voice", "number.right_voice"}
    agent._ha_client.get_entity_registry.assert_not_awaited()
    assert request_playback.get() is None


@pytest.mark.parametrize("chosen", ["media_player.tv", "media_player.left", "number.left_voice", None])
async def test_same_words_do_not_determine_target_or_force_an_action(setup_agent, chosen):
    agent = setup_agent()
    response = json.dumps({"action": "volume_up", "entity_id": chosen}) if chosen else "Which player?"
    agent._call_llm = AsyncMock(return_value=response)
    with (
        patch("app.agents.assistant_volume.execute_assistant_volume") as voice,
        patch("app.agents.media_executor.execute_media_action") as media,
    ):
        voice.return_value = media.return_value = {"success": True, "entity_id": chosen, "speech": "OK"}
        await agent.handle_task(_task("turn it up"))
        agent._call_llm.assert_awaited_once()
        if chosen == "number.left_voice":
            assert voice.await_args.args[1] == chosen
            media.assert_not_awaited()
        elif chosen:
            assert media.await_args.args[0]["entity_id"] == chosen
            voice.assert_not_awaited()
        else:
            voice.assert_not_awaited()
            media.assert_not_awaited()


@pytest.mark.parametrize(("target", "explicit"), [("ma_left", False), ("sonos", True)])
async def test_music_choice_survives_candidate_limit_and_respects_explicit_target(setup_agent, target, explicit):
    entries = [_player(f"p{i}", "office") for i in range(25)] + [
        _player("left"),
        _player("ma_left", None),
        _player("ma_right"),
        _player("sonos", "den"),
    ]
    agent = setup_agent(MusicAgent, entries)
    action = {"action": "play_media", "entity_id": f"media_player.{target}", "parameters": {"media_id": "jazz"}}
    agent._call_llm = AsyncMock(return_value=json.dumps(action))
    with patch("app.agents.music_executor.execute_music_action") as execute:
        execute.return_value = {"success": True, "entity_id": action["entity_id"], "speech": "OK"}
        result = await agent.handle_task(_task("play jazz on sonos" if explicit else "play jazz"))
        system = agent._call_llm.await_args.args[0][0]["content"]
        assert "Music Assistant, linked to listening device, mirror of media_player.left" in system
        assert "Music Assistant, linked to another device" in system
        assert "media_player.p20" not in system
        assert execute.await_args.args[0]["entity_id"] == action["entity_id"]
        assert result.action_executed.cacheable is False


@pytest.mark.parametrize("target", ["number.right_voice", "number.left_voice", "number.thermostat"])
async def test_hidden_or_unrelated_control_cannot_be_chosen(setup_agent, target):
    agent = setup_agent()
    agent._call_llm = AsyncMock(return_value=json.dumps({"action": "volume_up", "entity_id": target}))
    with (
        patch("app.agents.playback_defaults.entity_is_visible", return_value=False),
        patch("app.agents.assistant_volume.execute_assistant_volume") as voice,
        patch("app.agents.media_executor.execute_media_action") as media,
    ):
        await agent.handle_task(_task("make yourself louder"))
        assert target not in agent._call_llm.await_args_list[0].args[0][0]["content"]
        voice.assert_not_awaited()
        media.assert_not_awaited()


async def test_cold_registry_and_shared_volume(setup_agent):
    agent = setup_agent()
    client = agent._ha_client
    client.cached_entities_for_device.side_effect = [None, ("assist_satellite.left", "media_player.left")]
    agent._call_llm = AsyncMock(return_value="Which player?")
    await agent.handle_task(_task("turn it up"))
    assert "Voice volume: shared" in agent._call_llm.await_args.args[0][0]["content"]
    client.get_entity_registry.assert_awaited_once_with()


def _registry_client():
    client = MagicMock()
    client.cached_entities_for_device.return_value = ("assist_satellite.left", "media_player.left")
    client.cached_is_assistant_volume.return_value = False
    client.cached_entity_platform.return_value = "esphome"
    client.cached_media_player_sources.return_value = ()
    return client


@pytest.mark.parametrize(
    ("preferred", "label"),
    [
        ("media_player.den", "preferred for music"),
        ("media_player.left", "preferred for music, listening device, in this room"),
    ],
)
async def test_visible_preferred_player_is_labelled_first_and_kept_local(profiles, preferred, label):
    profiles["left"] = SatelliteProfile(preferred_player=preferred)
    visible = [_player("left"), _player("den", "den")]
    result = await satellite_playback_defaults(
        TaskContext(device_id="left", area_id="hall"), _registry_client(), visible, "music-agent", MagicMock()
    )
    assert result.labels[preferred] == label
    assert preferred in result.local_candidates


async def test_invisible_preferred_player_adds_nothing(profiles):
    profiles["left"] = SatelliteProfile(preferred_player="media_player.hidden")
    visible = [_player("left"), _player("den", "den")]
    result = await satellite_playback_defaults(
        TaskContext(device_id="left", area_id="hall"), _registry_client(), visible, "music-agent", MagicMock()
    )
    assert "media_player.hidden" not in result.labels
    assert "media_player.hidden" not in result.local_candidates
    assert all("preferred for music" not in label for label in result.labels.values())


async def test_profile_failure_keeps_the_other_defaults(monkeypatch):
    monkeypatch.setattr(SatelliteProfileRepository, "get", AsyncMock(side_effect=RuntimeError("db locked")))
    visible = [_player("left"), _player("den", "den")]
    result = await satellite_playback_defaults(
        TaskContext(device_id="left", area_id="hall"), _registry_client(), visible, "music-agent", MagicMock()
    )
    assert result is not None
    assert result.labels == {"media_player.left": "listening device, in this room"}
    assert result.local_candidates == frozenset({"media_player.left"})


def _ma_client(members=("assist_satellite.left", "media_player.left")):
    client = _registry_client()
    client.cached_entities_for_device.return_value = members
    client.cached_entity_platform.side_effect = lambda eid: "music_assistant" if ".ma_" in eid else "esphome"
    # Automatic link: every Music Assistant player points at a player of another device.
    client.cached_media_player_sources.side_effect = lambda eid: ("media_player.other",) if ".ma_" in eid else ()
    return client


async def _defaults(client, visible):
    return await satellite_playback_defaults(
        TaskContext(device_id="left", area_id="hall"), client, visible, "music-agent", MagicMock()
    )


async def test_manual_link_labels_mirror_and_overrides_automatic_source(profiles):
    profiles["left"] = SatelliteProfile(linked_player="media_player.ma_echo")
    visible = [_player("left"), _player("ma_echo", None), _player("ma_kitchen", None)]
    result = await _defaults(_ma_client(), visible)
    assert result.labels["media_player.ma_echo"] == (
        "Music Assistant, linked to listening device, mirror of media_player.left"
    )
    assert "media_player.ma_echo" in result.local_candidates
    # Only the manually linked player loses its automatic source facts.
    assert result.labels["media_player.ma_kitchen"] == "Music Assistant, linked to another device"
    assert "media_player.ma_kitchen" not in result.local_candidates


async def test_manual_link_without_a_single_own_player_has_no_mirror(profiles):
    profiles["left"] = SatelliteProfile(linked_player="media_player.ma_echo")
    members = ("assist_satellite.left", "media_player.left", "media_player.left_2")
    visible = [_player("left"), _player("left_2"), _player("ma_echo", None)]
    result = await _defaults(_ma_client(members), visible)
    assert result.labels["media_player.ma_echo"] == "Music Assistant, linked to listening device"


async def test_invisible_linked_player_adds_nothing(profiles):
    profiles["left"] = SatelliteProfile(linked_player="media_player.ma_hidden")
    visible = [_player("left"), _player("ma_kitchen", None)]
    result = await _defaults(_ma_client(), visible)
    assert "media_player.ma_hidden" not in result.labels
    assert "media_player.ma_hidden" not in result.local_candidates


async def test_linked_and_preferred_player_keeps_preferred_first(profiles):
    profiles["left"] = SatelliteProfile(linked_player="media_player.ma_echo", preferred_player="media_player.ma_echo")
    visible = [_player("left"), _player("ma_echo", None)]
    result = await _defaults(_ma_client(), visible)
    assert result.labels["media_player.ma_echo"] == (
        "preferred for music, Music Assistant, linked to listening device, mirror of media_player.left"
    )


async def test_preferred_player_survives_candidate_limit_and_guides_the_prompt(setup_agent, profiles):
    profiles["left"] = SatelliteProfile(preferred_player="media_player.sonos")
    entries = [_player(f"p{i}", "office") for i in range(25)] + [_player("left"), _player("sonos", "den")]
    agent = setup_agent(MusicAgent, entries)
    agent._call_llm = AsyncMock(return_value="Which player?")
    await agent.handle_task(_task("play jazz"))
    system = agent._call_llm.await_args.args[0][0]["content"]
    assert "media_player.sonos — sonos (idle) [preferred for music]" in system
    assert "prefer the candidate marked preferred for music" in system
    assert "media_player.p20" not in system


async def test_light_recall_remains_room_relative(setup_agent):
    entries = [
        EntityIndexEntry(entity_id=f"light.{area}", friendly_name="Ceiling", domain="light", area=area)
        for area in ("den", "hall")
    ]
    agent = setup_agent(LightAgent, entries)
    block, recalled = await agent._build_query_candidate_context(_task("switch on the light"))
    assert recalled[0][0].entity_id == "light.hall"
    assert "listening device" not in block
    agent._ha_client.cached_entities_for_device.assert_not_called()
