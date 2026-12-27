"""Recorder boundaries and home settings when only partial HA data is available."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.db.repository import SettingsRepository
from app.ha_client import history_util, home_context
from app.ha_client.history_query import execute_recorder_history_query
from app.models.agent import TaskContext


async def _query(ha, parameters=None, tz="UTC"):
    return await execute_recorder_history_query(
        "sensor.office",
        "Office",
        parameters or {},
        ha,
        allowed_domains=frozenset({"sensor"}),
        task_context=TaskContext(timezone=tz),
    )


async def test_history_window_uses_local_midnights_across_daylight_saving():
    ha = SimpleNamespace(get_history_period=AsyncMock(return_value=[]))
    result = await _query(ha, {"start": "2026-03-29", "end": "2026-03-30"}, "Europe/Berlin")
    assert result["success"] and not result["cacheable"]
    request = ha.get_history_period.await_args
    assert request.args == (datetime(2026, 3, 28, 23, tzinfo=UTC),)
    assert request.kwargs["end_time_utc"] == datetime(2026, 3, 29, 22, tzinfo=UTC)


@pytest.mark.parametrize(
    "start,end", [("invalid", "2026-01-03"), ("2026-01-03", "2026-01-03"), ("2026-01-01", "2026-01-09")]
)
async def test_invalid_window_is_rejected_before_fetch(start, end):
    ha = SimpleNamespace(get_history_period=AsyncMock())
    result = await _query(ha, {"start": start, "end": end})
    assert not result["success"] and not result["cacheable"]
    ha.get_history_period.assert_not_awaited()


async def test_maximum_history_period_is_available_even_with_invalid_home_zone():
    ha = SimpleNamespace(get_history_period=AsyncMock(return_value=[]))
    assert (await _query(ha, {"period": "last_week"}, "Invalid/Local"))["success"]
    request = ha.get_history_period.await_args
    assert request.kwargs["end_time_utc"] - request.args[0] == timedelta(days=7)
    assert request.args[0].tzinfo == UTC


@pytest.mark.parametrize("present", [True, False])
async def test_unavailable_recorder_does_not_fetch_live_state_or_cache_failure(present):
    ha = SimpleNamespace(get_state=AsyncMock())
    if present:
        ha.get_history_period = AsyncMock(side_effect=OSError)
    result = await _query(ha)
    assert not result["success"] and not result["cacheable"]
    ha.get_state.assert_not_awaited()


@pytest.mark.parametrize("state", [None, {}, OSError])
async def test_history_uses_recorder_units_if_current_state_is_unavailable(state):
    rows = [
        {"state": "3", "last_changed": "invalidTtimestamp"},
        {"state": "7", "attributes": {"unit_of_measurement": "kWh"}},
    ]
    ha = SimpleNamespace(get_history_period=AsyncMock(return_value=[rows]), get_state=AsyncMock(side_effect=[state]))
    result = await _query(ha)
    assert result["success"] and "average 5.00 kWh" in result["speech"]


async def test_cancellation_of_live_unit_read_propagates():
    ha = SimpleNamespace(
        get_history_period=AsyncMock(return_value=[]), get_state=AsyncMock(side_effect=asyncio.CancelledError)
    )
    with pytest.raises(asyncio.CancelledError):
        await _query(ha)


def test_large_history_limits_spoken_transitions():
    rows = [{"state": f"mode_{index}"} for index in range(history_util.MAX_SUMMARY_POINTS * 2)]
    speech = history_util.summarize_history_for_speech("sensor.mode", "Mode", [rows], display_tz=UTC)
    assert speech.count("(from ") == 12
    assert "mode_0 " in speech and "more updates" in speech


async def test_concurrent_refresh_uses_one_ha_snapshot_and_per_field_overrides(monkeypatch):
    provider = home_context.HomeContextProvider()
    monkeypatch.setattr(SettingsRepository, "get_value", AsyncMock(side_effect=["  Europe/London  ", "  "]))
    ha = SimpleNamespace(get_config=AsyncMock(return_value={"location_name": "Office", "time_zone": "UTC"}))
    first, second = await asyncio.gather(provider.refresh(ha), provider.refresh(ha))
    assert first == second == home_context.HomeContext(timezone="Europe/London", location_name="Office")
    ha.get_config.assert_awaited_once()


async def test_invalid_zone_retains_location_and_uses_utc_for_task_clock(monkeypatch):
    ctx = TaskContext()
    invalid = home_context.HomeContext(timezone="Invalid/Local", location_name="Office")
    monkeypatch.setattr(home_context.home_context_provider, "get", AsyncMock(return_value=invalid))
    before = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    await home_context.populate_task_context_home_context(ctx, object())
    assert ctx.local_time in {before, datetime.now(UTC).strftime("%Y-%m-%d %H:%M")}
    assert ctx.location_name == "Office"


async def test_home_context_lookup_failure_is_optional_but_cancellation_propagates(monkeypatch):
    ctx = TaskContext(location_name="Keep")
    get = AsyncMock(side_effect=[OSError, asyncio.CancelledError, asyncio.CancelledError])
    monkeypatch.setattr(home_context.home_context_provider, "get", get)
    await home_context.populate_task_context_home_context(ctx, object())
    assert ctx.location_name == "Keep"
    with pytest.raises(asyncio.CancelledError):
        await home_context.populate_task_context_home_context(ctx, object())
    with pytest.raises(asyncio.CancelledError):
        await home_context.resolve_home_zone(object())
