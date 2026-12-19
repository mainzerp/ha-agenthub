"""Control a satellite's separate assistant volume through its HA number entity."""

from decimal import ROUND_HALF_UP, Decimal, DecimalException
from typing import Any

from app.agents.action_executor import _validate_direct_entity_id, call_service_with_verification


def _target_value(action: dict, state: dict) -> float:
    from app.agents.media_executor import normalize_volume_level

    attrs = state["attributes"]
    low, high, step = (Decimal(str(attrs[key])) for key in ("min", "max", "step"))
    current = Decimal(str(state["state"]))
    if not all(value.is_finite() for value in (current, low, high, step)):
        raise ValueError("Invalid assistant volume state")
    span = high - low
    if not low <= current <= high or not 0 < step <= span:
        raise ValueError("Invalid assistant volume range")

    name = action["action"].lower()
    params = action.get("parameters") or {}
    if not isinstance(params, dict):
        raise ValueError("Invalid volume parameters")
    if name in ("volume_set", "set_volume") and "volume_level" in params:
        target = low + span * Decimal(str(normalize_volume_level(params["volume_level"])))
    else:
        if name in ("volume_up", "volume_down"):
            delta = Decimal("0.1") if name == "volume_up" else Decimal("-0.1")
        elif name in ("volume_set", "set_volume"):
            delta = Decimal(str(params["volume_delta"]))
            if not delta.is_finite() or not -1 <= delta <= 1:
                raise ValueError("Invalid volume delta")
        else:
            raise ValueError("Unsupported volume action")
        # Even a small relative adjustment should move a coarse control one step.
        change = max(step, abs(delta) * span).copy_sign(delta) if delta else Decimal(0)
        target = current + change

    steps = ((target - low) / step).to_integral_value(rounding=ROUND_HALF_UP)
    return float(min(high, max(low, low + steps * step)))


async def execute_assistant_volume(
    action: dict, entity_id: str, ha_client: Any, entity_index: Any, agent_id: str | None
) -> dict:
    """Use only the volume control identified by the origin device's registry metadata."""
    from app.agents.media_executor import _read_state

    failure = {"success": False, "entity_id": None, "new_state": None, "cacheable": False}
    if (
        not agent_id
        or entity_index is None
        or not await _validate_direct_entity_id(
            entity_id,
            lambda eid: eid.startswith("number."),
            agent_id=agent_id,
            entity_index=entity_index,
            allowed_domains=frozenset({"number"}),
        )
    ):
        return {**failure, "speech": "I could not find an available assistant volume control."}

    state = await _read_state(ha_client, entity_id)
    try:
        value = _target_value(action, state or {})
    except (DecimalException, KeyError, TypeError, ValueError, OverflowError):
        return {**failure, "entity_id": entity_id, "speech": "I could not determine the new assistant volume."}

    data = {"value": value}
    verify = await call_service_with_verification(
        ha_client, "number", "set_value", entity_id, service_data=data, expected_state=None
    )
    if not verify["success"]:
        return {**failure, "entity_id": entity_id, "speech": "I could not set the assistant volume."}

    return {
        "success": True,
        "action": action["action"].lower(),
        "entity_id": entity_id,
        "new_state": verify["observed_state"],
        "speech": "Assistant volume updated." if verify["verified"] else "I sent the assistant volume command.",
        "cacheable": False,
        "executed_command": {
            "domain": "number",
            "service": "set_value",
            "entity_id": entity_id,
            "service_data": data,
        },
    }
