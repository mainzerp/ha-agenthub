"""A display losing a race, timing out or lacking a valid result must never affect speech."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents import visual_delivery
from app.agents.visual_delivery import DisplayDelivery, visual_from_result
from app.models.agent import TaskContext
from app.models.visual import WeatherForecast

FORECAST = WeatherForecast(
    kind="weather_forecast",
    forecast_type="daily",
    entity_id="weather.home",
    periods=[{"datetime": "2026-12-22", "condition": "rainy"}],
)


@pytest.mark.parametrize(
    "change",
    [
        {"success": False},
        {"success": 1},
        {"action": "turn_on"},
        {"entity_id": "weather.other"},
        {"multi_action": True},
        {"noop": True},
    ],
)
def test_visual_requires_matching_completed_action(change):
    action = {"success": True, "action": "query_weather_forecast", "entity_id": "weather.home"}
    result = {"metadata": {"visual_response": FORECAST.model_dump(mode="json")}, "action_executed": action}
    assert visual_from_result(result) == FORECAST
    action.update(change)
    assert visual_from_result(result) is None


async def test_new_delivery_replaces_only_the_same_device_even_with_shared_conversation():
    first = TaskContext(source="ha", device_id="a" * 32)
    second = TaskContext(source="ha", device_id="b" * 32)
    delivery = DisplayDelivery()
    started = asyncio.Event()
    cancelled = asyncio.Event()
    received = []

    async def show(*, device_id, conversation_id, visual):
        if not started.is_set():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        received.append((device_id, conversation_id, visual))

    adapter = SimpleNamespace(show=show)
    delivery.submit(adapter, first, "shared", FORECAST)
    await asyncio.wait_for(started.wait(), 1)
    delivery.submit(adapter, second, "shared", FORECAST)
    delivery.submit(adapter, first, "new", FORECAST)
    await asyncio.wait_for(cancelled.wait(), 1)
    await asyncio.gather(*delivery._pending.values())
    assert set(received) == {(second.device_id, "shared", FORECAST), (first.device_id, "new", FORECAST)}
    assert not delivery._pending


async def test_timeout_removes_pending_delivery_without_retry(monkeypatch):
    monkeypatch.setattr(visual_delivery, "_DISPLAY_TIMEOUT_S", 0.01)
    delivery = DisplayDelivery()

    async def blocked(**kwargs):
        await asyncio.Event().wait()

    adapter = SimpleNamespace(show=AsyncMock(side_effect=blocked))
    delivery.submit(adapter, TaskContext(source="ha", device_id="a" * 32), "test", FORECAST)
    await asyncio.wait_for(asyncio.gather(*delivery._pending.values()), 1)
    assert not delivery._pending
    adapter.show.assert_awaited_once()
