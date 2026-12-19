"""A separate assistant volume control is selected by device metadata only."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.assistant_volume import execute_assistant_volume

CONTROL = "number.hall_assistant_volume"


@pytest.fixture
def volume(monkeypatch):
    visible = AsyncMock(return_value=True)
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", visible)
    index = SimpleNamespace(get_by_id=Mock(return_value=object()))
    state = {"state": "40.0", "attributes": {"min": 0, "max": 100, "step": 1}}
    client = AsyncMock()
    client.get_state.return_value = state
    verify = AsyncMock(return_value={"success": True, "verified": True, "observed_state": "50.0"})
    monkeypatch.setattr("app.agents.assistant_volume.call_service_with_verification", verify)
    return SimpleNamespace(index=index, client=client, state=state, visible=visible, verify=verify)


@pytest.mark.parametrize(
    ("name", "params", "expected"),
    [
        ("volume_up", {}, 50),
        ("volume_down", {}, 30),
        ("set_volume", {"volume_delta": -0.15}, 25),
        ("set_volume", {"volume_delta": 0.8}, 100),
        ("set_volume", {"volume_delta": -0.8}, 0),
        ("set_volume", {"volume_level": 0.25}, 25),
        ("volume_set", {"volume_level": 75}, 75),
        ("volume_set", {"volume_delta": -0.15}, 25),
    ],
)
async def test_adjusts_only_the_origin_control(volume, name, params, expected):
    action = {"action": name, "parameters": params, "entity_id": "number.unrelated"}
    result = await execute_assistant_volume(action, CONTROL, volume.client, volume.index, "media-agent")
    volume.visible.assert_awaited_once_with("media-agent", CONTROL, volume.index)
    volume.client.get_state.assert_awaited_once_with(CONTROL)
    volume.verify.assert_awaited_once_with(
        volume.client, "number", "set_value", CONTROL, service_data={"value": expected}, expected_state=None
    )
    assert result["success"] and not result["cacheable"]
    assert result["executed_command"] == {
        "domain": "number",
        "service": "set_value",
        "entity_id": CONTROL,
        "service_data": {"value": expected},
    }


@pytest.mark.parametrize(("params", "expected"), [({"volume_level": 0.51}, 0.6), ({"volume_delta": -0.01}, 0.2)])
async def test_native_range_and_step(volume, params, expected):
    volume.state.update(state="0.4", attributes={"min": 0.2, "max": 1, "step": 0.2})
    action = {"action": "set_volume", "parameters": params}
    result = await execute_assistant_volume(action, CONTROL, volume.client, volume.index, "music-agent")
    assert result["executed_command"]["service_data"] == {"value": expected}


@pytest.mark.parametrize("reason", ["hidden", "missing", "wrong_domain", "no_agent", "no_index"])
async def test_rejects_unvalidated_controls_before_read(volume, reason):
    control = "media_player.hall" if reason == "wrong_domain" else CONTROL
    agent = None if reason == "no_agent" else "media-agent"
    index = None if reason == "no_index" else volume.index
    if reason == "hidden":
        volume.visible.return_value = False
    if reason == "missing":
        volume.index.get_by_id.return_value = None
    result = await execute_assistant_volume({"action": "volume_up"}, control, volume.client, index, agent)
    assert not result["success"] and result["entity_id"] is None
    volume.client.get_state.assert_not_awaited()
    volume.verify.assert_not_awaited()


@pytest.mark.parametrize(
    ("state", "params"),
    [
        ({"state": "unavailable"}, {"volume_delta": 0.1}),
        ({"state": "NaN"}, {"volume_level": 0.1}),
        ({"attributes": {}}, {"volume_level": 0.1}),
        ({"attributes": {"min": 0, "max": 100, "step": 0}}, {"volume_delta": -0.1}),
        ({}, {"volume_level": True}),
        ({}, {"volume_delta": float("inf")}),
        ({}, {}),
    ],
)
async def test_invalid_input_never_writes(volume, state, params):
    volume.state.update(state)
    action = {"action": "set_volume", "parameters": params}
    result = await execute_assistant_volume(action, CONTROL, volume.client, volume.index, "music-agent")
    assert not result["success"]
    volume.verify.assert_not_awaited()


async def test_failed_write_is_reported(volume):
    volume.verify.return_value = {"success": False}
    result = await execute_assistant_volume(
        {"action": "volume_up"}, CONTROL, volume.client, volume.index, "media-agent"
    )
    assert not result["success"] and "executed_command" not in result
