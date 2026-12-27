"""Light and cover service payloads, conditional writes and Recorder lookup boundaries."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents import action_executor as actions
from app.agents import cover_executor as covers
from app.agents import light_executor as lights
from app.security.sensitive_actions import SensitiveActionBlocked


async def test_rest_verification_ignores_invalid_and_unrelated_state_changes_without_a_waiter():
    changed = [None, {"entity_id": "light.other", "state": "on"}]
    client = SimpleNamespace(
        expect_state=Mock(side_effect=TypeError("unsupported waiter options")),
        call_service=AsyncMock(side_effect=[changed, [*changed, {"entity_id": "light.hall", "state": "on"}]]),
    )
    args = {"expected_state": "on", "ws_timeout": 0, "poll_interval": 0, "poll_max": 0}
    first = await actions.call_service_with_verification(client, "light", "turn_on", "light.hall", **args)
    assert first["observed_state"] is None and not first["verified"] and not first["cacheable"]
    second = await actions.call_service_with_verification(client, "light", "turn_on", "light.hall", **args)
    assert second["verified"] and second["observed_state"] == "on"
    assert client.call_service.await_count == 2


async def test_last_moment_approval_refusal_never_echoes_a_code_or_retries(monkeypatch):
    monkeypatch.setattr(actions, "evaluate_approval_gate", AsyncMock(return_value=None))
    client = SimpleNamespace(
        call_service=AsyncMock(
            side_effect=SensitiveActionBlocked("lock", "unlock", ["lock.entry"], "approval required")
        )
    )
    result = await actions.call_service_with_verification(
        client,
        "lock",
        "unlock",
        "lock.entry",
        service_data={"code": "test-only"},
        wait_for_state=False,
        ws_timeout=0,
        poll_interval=0,
        poll_max=0,
    )
    assert not result["success"] and result["cacheable"] is False
    assert result["approval"] == "refused" and "test-only" not in repr(result)
    client.call_service.assert_awaited_once()


@pytest.fixture
def devices(monkeypatch):
    entries = {
        f"{kind}.hall": SimpleNamespace(domain=kind, entity_id=f"{kind}.hall", friendly_name="Hall")
        for kind in ("cover", "light", "switch")
    }
    index = SimpleNamespace(get_by_id=entries.get)
    monkeypatch.setattr(actions, "entity_is_visible", AsyncMock(return_value=True))
    verify = AsyncMock(return_value={"success": True, "verified": True, "observed_state": "on"})
    monkeypatch.setattr(lights, "call_service_with_verification", verify)
    monkeypatch.setattr(covers, "call_service_with_verification", verify)
    ha = AsyncMock()
    ha.get_state.return_value = {"state": "off", "attributes": {}}

    async def execute(kind, name, params=None, **extra):
        dispatch = covers.execute_cover_action if kind == "cover" else lights.execute_light_action
        command = {"action": name, "entity_id": f"{kind}.hall", "parameters": params or {}, **extra}
        return await dispatch(command, ha, index, None, agent_id=f"{kind}-agent")

    return SimpleNamespace(ha=ha, execute=execute, verify=verify)


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"rgb_color": [16, 24, 32], "transition": "1.5"}, {"rgb_color": [16, 24, 32], "transition": 1.5}),
        ({"hs_color": [30, 70]}, {"hs_color": [30.0, 70.0]}),
        ({"xy_color": [0.2, 0.75]}, {"xy_color": [0.2, 0.75]}),
        ({"white": 75.8}, {"white": 75}),
    ],
)
async def test_valid_light_options_are_forwarded_in_ha_format(devices, params, expected):
    result = await devices.execute("light", "turn_on", params)
    assert result["success"] and result["executed_command"]["service_data"] == expected
    assert devices.verify.await_args.kwargs["service_data"] == expected


@pytest.mark.parametrize(
    "params",
    [
        ["rgb_color"],
        {"brightness": True},
        {"color_name": " "},
        {"rgb_color": [True, 12, 30]},
        {"rgb_color": [10, 20]},
        {"hs_color": [60, "unknown"]},
        {"xy_color": [0.3]},
        {"transition": "slow"},
    ],
)
async def test_invalid_options_do_not_degrade_into_plain_light_on(devices, params):
    result = await devices.execute("light", "turn_on", params)
    assert not result["success"] and result["cacheable"] is False
    devices.verify.assert_not_awaited()


async def test_brightness_only_light_refuses_temperature(devices):
    devices.ha.get_state.return_value = {"state": "on", "attributes": {"supported_color_modes": ["brightness"]}}
    result = await devices.execute("light", "set_color_temp", {"kelvin": 3500})
    assert not result["success"] and "temperature" in result["speech"]
    devices.verify.assert_not_awaited()


@pytest.mark.parametrize(("kind", "expected"), [("light", {"transition": 2.5}), ("switch", {})])
async def test_toggle_only_forwards_compatible_options_and_does_not_invent_final_state(devices, kind, expected):
    devices.verify.return_value = {"success": True, "observed_state": None, "verified": False}
    result = await devices.execute(kind, "toggle", {"brightness": 55, "transition": "2.5"})
    assert result["success"] and result["cacheable"] is False
    assert result["new_state"] is None and "toggle" in result["speech"]
    assert result["executed_command"]["service_data"] == expected
    assert devices.verify.await_args.args[1] == kind


def test_response_scanner_skips_malformed_condition_but_keeps_later_conditional_action():
    invalid = {"action": "turn_on", "entity": "Hall", "condition": None}
    blank = {"action": " ", "entity": "Kitchen"}
    valid = {"action": "turn_off", "entity": "Room {1}", "condition": {"entity": "Hall", "state": "off"}}
    prefix = "prefix {broken " + json.dumps(blank) + json.dumps(invalid)
    text = prefix + json.dumps(valid)
    assert actions.find_rejected_action_objects(text) == [blank, invalid]
    assert actions.parse_actions(text) == [valid]
    assert actions._try_parse_json_with_action(prefix) is None
    assert actions._try_parse_json_with_action(text) == valid


@pytest.mark.parametrize("fault", ["malformed", "lookup", "no_state", "unknown_operator"])
async def test_conditional_light_action_never_writes_without_positive_check(devices, monkeypatch, fault):
    condition = {"entity": "Kitchen", "state": "off"}
    resolve = AsyncMock(return_value={"entity_id": "light.kitchen"})
    monkeypatch.setattr(actions, "resolve_entity_deterministic_first", resolve)
    if fault == "malformed":
        del condition["entity"]
    elif fault == "lookup":
        resolve.side_effect = OSError("lookup failed")
    elif fault == "no_state":
        devices.ha.get_state.side_effect = [{"state": "off"}, None]
    else:
        condition["operator"] = "unknown"
    result = await devices.execute("light", "turn_on", condition=condition)
    if fault == "unknown_operator":
        assert "Skipped" in result["speech"]
    else:
        assert not result["success"] and "condition" in result["speech"]
    assert result["cacheable"] is False
    devices.verify.assert_not_awaited()


@pytest.mark.parametrize(("position", "expected"), [(0, "closed"), (52, None), (100, "open")])
async def test_cover_verifies_only_end_positions_and_passes_through_device_class(devices, position, expected):
    devices.ha.get_state.return_value = {"state": "open", "attributes": {"device_class": "blind"}}
    devices.verify.return_value = {"success": True, "observed_state": expected, "verified": False}
    result = await devices.execute("cover", "set_cover_position", {"position": str(position)})
    assert result["success"] and result["executed_command"]["service_data"] == {"position": position}
    options = devices.verify.await_args.kwargs
    assert options["expected_state"] == expected
    assert options["device_class"] == "blind" and options["device_class_known"]


async def test_cover_refuses_non_numeric_position(devices):
    result = await devices.execute("cover", "set_cover_position", {"position": "unknown"})
    assert not result["success"] and result["cacheable"] is False
    devices.verify.assert_not_awaited()


@pytest.mark.parametrize(
    ("kind", "attrs", "phrases"),
    [
        ("cover", {"current_position": 40, "current_tilt_position": 80}, ("position 40%", "tilt 80%")),
        ("light", {"rgb_color": [22, 30, 40], "color_temp": 242}, ("RGB [22, 30, 40]", "242 mireds")),
    ],
)
async def test_state_query_preserves_device_specific_details(devices, kind, attrs, phrases):
    devices.ha.get_state.return_value = {"state": "on", "attributes": attrs}
    result = await devices.execute(kind, f"query_{kind}_state")
    assert result["success"] and all(p in result["speech"] for p in phrases)


@pytest.mark.parametrize("kind", ["light", "cover"])
async def test_unavailable_state_and_failed_listing_cannot_claim_success(devices, kind):
    devices.ha.get_state.side_effect = [None, OSError("private detail")]
    devices.ha.get_states.side_effect = OSError("private detail")
    missing = await devices.execute(kind, f"query_{kind}_state")
    failed = await devices.execute(kind, f"query_{kind}_state")
    listing = await devices.execute(kind, f"list_{kind}s")
    for result in (missing, failed, listing):
        assert not result["success"] and "private detail" not in result["speech"]
    devices.verify.assert_not_awaited()


async def test_cover_listing_does_not_expose_unrelated_entities(devices):
    devices.ha.get_states.return_value = [{"entity_id": "light.hall", "state": "off"}]
    result = await devices.execute("cover", "list_covers")
    assert result["success"] and "No cover" in result["speech"] and "hall" not in result["speech"]


@pytest.mark.parametrize(
    ("kind", "module", "dispatch"),
    [
        ("cover", covers, covers.execute_cover_action),
        ("light", lights, lights.execute_light_action),
    ],
)
async def test_unresolved_history_never_reaches_recorder(devices, monkeypatch, kind, module, dispatch):
    lookup = AsyncMock(side_effect=OSError("lookup failed"))
    monkeypatch.setattr(actions, "resolve_entity_deterministic_first", lookup)
    history = AsyncMock()
    monkeypatch.setattr(module, "execute_recorder_history_query", history)
    result = await dispatch(
        {"action": "query_entity_history", "entity": "Hall"}, devices.ha, object(), object(), agent_id=f"{kind}-agent"
    )
    assert not result["success"] and not result["cacheable"] and "visible" in result["speech"]
    assert kind in lookup.await_args.kwargs["allowed_domains"]
    history.assert_not_awaited()


async def test_cover_history_is_scoped_to_resolved_target_and_origin(devices, monkeypatch):
    lookup = AsyncMock(return_value={"entity_id": "cover.hall", "friendly_name": "Hall", "metadata": {}})
    monkeypatch.setattr(actions, "resolve_entity_deterministic_first", lookup)
    history = AsyncMock(return_value={"success": True, "speech": "Opened once."})
    monkeypatch.setattr(covers, "execute_recorder_history_query", history)
    context = object()
    params = {"hours": 24}
    result = await covers.execute_cover_action(
        {"action": "query_entity_history", "entity": "Hall", "parameters": params},
        devices.ha,
        object(),
        object(),
        agent_id="cover-agent",
        preferred_area_id="hall",
        task_context=context,
    )
    assert result == history.return_value
    assert lookup.await_args.kwargs["preferred_area_id"] == "hall"
    assert lookup.await_args.kwargs["allowed_domains"] == {"cover"}
    history.assert_awaited_once_with(
        "cover.hall", "Hall", params, devices.ha, allowed_domains={"cover"}, task_context=context
    )
