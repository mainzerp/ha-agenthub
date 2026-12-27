"""Automation proposals and confirmed writes under invalid targets and HA failures."""

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import automation_executor as auto
from app.agents.approval import ApprovalStore
from app.agents.automation_confirmation import AutomationConfirmationStore

_TARGET = "automation.hall"
_BASE = {
    "id": "cfg",
    "alias": "Hall",
    "trigger": {"platform": "sun", "event": "sunset"},
    "action": {"service": "light.turn_on", "entity_id": "light.hall"},
}
_CONVERSATION = "executor-proposal-test"


@pytest.fixture
def setup(monkeypatch):
    store = AutomationConfirmationStore()
    monkeypatch.setattr(auto, "confirmation_store", store)
    monkeypatch.setattr("app.agents.approval.approval_store", ApprovalStore())
    visibility = AsyncMock(return_value=True)
    monkeypatch.setattr("app.agents.action_executor.entity_is_visible", visibility)
    index = SimpleNamespace(get_by_id=Mock(return_value=SimpleNamespace(friendly_name="Hall")))
    ha = AsyncMock()
    ha.get_state.return_value = {"state": "on", "attributes": {"id": "cfg"}}
    ha.get_automation_config.return_value = _BASE

    async def execute(name, params=None):
        return await auto.execute_automation_action(
            {"action": name, "entity_id": _TARGET, "parameters": params or {}},
            ha,
            index,
            None,
            agent_id="automation-agent",
            conversation_id=_CONVERSATION,
        )

    return SimpleNamespace(ha=ha, execute=execute, store=store, visibility=visibility, index=index)


async def test_manual_trigger_forwards_explicit_condition_and_variables_and_reports_ha_failure(setup, monkeypatch):
    verify = AsyncMock(return_value={"success": False, "error": "offline"})
    monkeypatch.setattr(auto, "call_service_with_verification", verify)
    parameters = {"skip_condition": False, "variables": {"message": "Ready"}}
    result = await setup.execute("trigger_automation", parameters)
    assert not result["success"] and "offline" in result["speech"] and "Hall" in result["speech"]
    setup.visibility.assert_awaited_once_with("automation-agent", _TARGET, setup.index)
    verify.assert_awaited_once_with(
        setup.ha, "automation", "trigger", _TARGET, service_data=parameters, expected_state=None
    )


@pytest.mark.parametrize(
    "name", ["enable_automation", "query_automation_state", "get_automation_config", "update_automation"]
)
@pytest.mark.parametrize("failed", [True, False])
async def test_resolver_failure_or_different_domain_stops_before_contacting_ha(setup, monkeypatch, name, failed):
    setup.visibility.return_value = False
    resolve = AsyncMock(
        return_value={"entity_id": "switch.hall", "friendly_name": "Hall", "speech": None, "metadata": {}}
    )
    if failed:
        resolve.side_effect = OSError("index unavailable")
    monkeypatch.setattr(auto, "resolve_entity_deterministic_first", resolve)
    result = await setup.execute(name)
    assert not result["success"] and result["entity_id"] is None
    assert resolve.await_args.kwargs["allowed_domains"] == {"automation"}
    assert not setup.ha.mock_calls


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("query_automation_state", "retrieve state"),
        ("delete_automation", "editable configuration"),
        ("list_automations", "offline"),
    ],
)
async def test_unavailable_state_cannot_create_a_pending_change(setup, name, message):
    setup.ha.get_state.return_value = None
    setup.ha.get_states.side_effect = OSError("offline")
    result = await setup.execute(name)
    assert not result["success"] and message in result["speech"]
    assert setup.store.get(_CONVERSATION) == ("none", None)


@pytest.mark.parametrize(
    ("step", "reason"),
    [
        ({"action": "light.turn_on", "target": {"entity_id": [None, 42]}}, "plain entity ids"),
        ({"action": "cover.open_cover", "entity_id": " , all, "}, "name the entities"),
        ({"action": "cover.open_cover", "target": [{"entity_id": "cover.gate"}]}, "indirect target"),
        (
            {
                "action": "cover.open_cover",
                "target": {"entity_id": "cover.shade, "},
                "data": {"options": {"extra": {"entity_id": "cover.gate"}}},
            },
            "indirect target",
        ),
        ({"action": "{{ selected }}"}, "templated service"),
        ({"service_template": "{{ selected }}"}, "templated service"),
        ({"service": "missing_domain"}, "invalid service"),
    ],
)
async def test_invalid_or_unverifiable_action_never_reaches_confirmation(setup, step, reason):
    config = {**_BASE, "action": [{"sequence": [step]}]}
    result = await setup.execute("create_automation", {"config": config})
    assert not result["success"] and reason in result["speech"]
    assert setup.store.get(_CONVERSATION) == ("none", None)
    assert not setup.ha.mock_calls


async def test_zone_scene_and_entity_references_are_validated_without_an_index():
    config = {"trigger": {"zone": "zone.home"}, "action": [{"scene": "scene.dark"}, {"entity_id": "light.hall"}]}
    messages = await auto._validate_automation_config(config, None, None)
    assert len(messages) == 1
    assert all(entity in messages[0] for entity in ("zone.home", "scene.dark", "light.hall"))


async def test_unavailable_cover_class_blocks_opening_and_cancellation_propagates():
    config = {"actions": [{"service": "cover.open_cover", "target": {"entity_id": "cover.gate"}}]}
    getter = AsyncMock(side_effect=[OSError("offline"), asyncio.CancelledError()])
    index = SimpleNamespace(get_by_id_async=getter)
    problems = await auto._access_cover_problems(config, index)
    assert any("cover.gate" in problem and "not allowed" in problem for problem in problems)
    with pytest.raises(asyncio.CancelledError):
        await auto._access_cover_problems(config, index)


@pytest.mark.parametrize(
    ("name", "params", "reason"),
    [
        ("create_automation", {"config": []}, "Invalid"),
        ("update_automation", {"set": {"id": "new"}}, "No changes"),
        ("update_automation", {"set": {"alias": "Hall"}}, "would not change"),
        ("update_automation", {"set": {"actions": []}}, "at least one"),
        ("update_automation", {"set": {"trigger": []}}, "at least one"),
    ],
)
async def test_empty_invalid_or_ineffective_changes_are_not_proposed(setup, name, params, reason):
    result = await setup.execute(name, params)
    assert not result["success"] and reason in result["speech"]
    setup.ha.save_automation_config.assert_not_awaited()
    assert setup.store.get(_CONVERSATION) == ("none", None)


@pytest.mark.parametrize("name", ["get_automation_config", "update_automation"])
@pytest.mark.parametrize("error", [True, False])
async def test_empty_or_failed_config_read_never_yields_an_editable_proposal(setup, name, error):
    if error:
        setup.ha.get_automation_config.side_effect = OSError("offline")
    else:
        setup.ha.get_automation_config.return_value = None
    result = await setup.execute(name, {"set": {"alias": "Evening"}})
    assert not result["success"] and result["entity_id"] == _TARGET
    assert ("offline" if error else "retrieve") in result["speech"]
    assert setup.store.get(_CONVERSATION) == ("none", None)


async def test_cancellation_during_proposal_does_not_store_a_partial_update(setup):
    setup.ha.get_automation_config.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await setup.execute("update_automation", {"set": {"alias": "Evening"}})
    assert setup.store.get(_CONVERSATION) == ("none", None)


@pytest.mark.parametrize("kind", ["create", "update"])
async def test_visibility_lost_between_proposal_and_confirmation_blocks_the_write(setup, kind):
    new_action = {"service": "light.turn_off", "entity_id": "light.kitchen"}
    if kind == "update":
        params = {"set": {"unknown": "ignored"}, "add": {"action": new_action, "mode": "ignored"}}
    else:
        params = {"config": {**_BASE, "action": new_action}}
    proposal = await setup.execute(f"{kind}_automation", params)
    assert proposal["voice_followup"] and proposal["cacheable"] is False
    assert "light.turn_off" in proposal["speech"] and "light.kitchen" in proposal["speech"]
    status, change = setup.store.get(_CONVERSATION)
    assert status == "active" and change.kind == kind
    if kind == "update":
        assert "mode, unknown" in proposal["speech"]
        assert change.config == {**_BASE, "action": [_BASE["action"], new_action]}
    else:
        assert "id" not in change.config
    setup.visibility.return_value = False
    result = await auto.apply_pending_automation_change(change, setup.ha, setup.index)
    assert not result["success"] and "light.kitchen" in result["speech"]
    setup.ha.save_automation_config.assert_not_awaited()


@pytest.mark.parametrize("kind", ["create", "update", "delete"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_or_cancelled_confirmed_changes_do_not_report_success(setup, kind, cancel):
    if kind == "create":
        params = {"config": _BASE}
        setup.ha.get_automation_config.return_value = None
    else:
        params = {"set": {"alias": "Evening"}}
    proposal = await setup.execute(f"{kind}_automation", params)
    assert proposal["success"] and proposal["voice_followup"]
    _, change = setup.store.get(_CONVERSATION)
    writer = setup.ha.delete_automation_config if kind == "delete" else setup.ha.save_automation_config
    writer.assert_not_awaited()
    writer.side_effect = asyncio.CancelledError if cancel else OSError("offline")
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await auto.apply_pending_automation_change(change, setup.ha, setup.index)
    else:
        result = await auto.apply_pending_automation_change(change, setup.ha, setup.index)
        assert not result["success"] and "offline" in result["speech"]
    writer.assert_awaited_once()


async def test_missing_ha_connection_fails_before_confirmed_delete(setup):
    await setup.execute("delete_automation")
    _, change = setup.store.get(_CONVERSATION)
    result = await auto.apply_pending_automation_change(change, None, setup.index)
    assert not result["success"] and result["entity_id"] == _TARGET
    setup.ha.delete_automation_config.assert_not_awaited()


async def test_id_generation_falls_back_to_random_id_when_empty_or_all_alias_slots_taken(setup):
    assert re.fullmatch(r"ah_[a-f0-9]{8}", auto._generate_automation_id("!!"))
    generated = await auto._ensure_unique_automation_id(setup.ha, "Hall")
    assert re.fullmatch(r"ah_[a-f0-9]{8}", generated)
    assert generated not in {call.args[0] for call in setup.ha.get_automation_config.await_args_list}
    setup.ha.save_automation_config.assert_not_awaited()
