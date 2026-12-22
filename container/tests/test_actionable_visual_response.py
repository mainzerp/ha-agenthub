"""Weather visuals cross the actionable agent boundary only as validated metadata."""

import json
from unittest.mock import AsyncMock

import pytest

from app.agents.actionable import ClimateAgent
from app.models.visual import WeatherForecast
from tests.helpers import make_dispatch_task

FORECAST = {
    "kind": "weather_forecast",
    "entity_id": "weather.home",
    "forecast_type": "daily",
    "periods": [{"datetime": "2026-12-22", "condition": "sunny", "temperature": 21}],
}
QUERY = '```json\n{"action":"query_weather_forecast","entity":"Home","parameters":{"days":1}}\n```'


@pytest.fixture
def weather(monkeypatch):
    agent = ClimateAgent(ha_client=AsyncMock())
    executor = AsyncMock(
        return_value={
            "success": True,
            "entity_id": "weather.home",
            "speech": "Fine weather.",
            "cacheable": False,
            "metadata": {"resolution_path": "exact"},
            "visual_response": FORECAST,
        }
    )
    llm = AsyncMock(return_value=QUERY)
    monkeypatch.setattr(agent, "_call_llm", llm)
    monkeypatch.setattr(agent, "_do_execute", executor)
    monkeypatch.setattr(agent, "_candidate_context_or_none", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(agent, "_llm_call_deadline", AsyncMock(return_value=None))
    return agent, llm, executor


@pytest.mark.parametrize("stream", [True, False])
async def test_single_forecast_uses_only_result_metadata(weather, stream):
    agent, llm, executor = weather
    task = make_dispatch_task("Weather tomorrow at home")
    if stream:
        (chunk,) = [item async for item in agent.handle_task_stream(task)]
        assert chunk["done"] and chunk["token"] == "Fine weather."
        metadata, action = chunk["metadata"], chunk["action_executed"]
    else:
        result = await agent.handle_task(task)
        assert not result.error and result.speech == "Fine weather."
        metadata, action = result.metadata, result.action_executed
    assert metadata["resolution_path"] == "exact"
    assert metadata["visual_response"] == WeatherForecast.model_validate(FORECAST).model_dump(mode="json")
    assert json.loads(json.dumps(metadata)) == metadata
    assert action.entity_id == "weather.home" and not action.cacheable
    assert action.service_data == {"days": 1}
    assert "visual_response" not in action.model_dump_json()
    llm.assert_awaited_once()
    executor.assert_awaited_once()


@pytest.mark.parametrize(
    "override",
    [
        {"success": False},
        {"entity_id": "weather.remote"},
        {"voice_followup": True},
        {"directive": "delegate"},
        {"visual_response": None},
        {"visual_response": {**FORECAST, "device_id": "other"}},
        {"visual_response": {**FORECAST, "periods": []}},
    ],
)
async def test_unusable_visual_keeps_speech_and_drops_injected_metadata(weather, override):
    agent, _, executor = weather
    executor.return_value = {**executor.return_value, "metadata": {"visual_response": FORECAST}, **override}
    result = await agent.handle_task(make_dispatch_task())
    assert not result.error and result.speech == "Fine weather."
    assert "visual_response" not in result.metadata


async def test_multi_action_does_not_promote_first_forecast(weather):
    agent, llm, executor = weather
    llm.return_value = QUERY + "\n" + QUERY.replace("Home", "Away")
    executor.return_value = {**executor.return_value, "metadata": {"visual_response": FORECAST}}
    result = await agent.handle_task(make_dispatch_task())
    assert not result.error and len(result.actions_executed) == 2
    assert "visual_response" not in result.model_dump_json()


async def test_other_action_cannot_supply_a_forecast(weather):
    agent, llm, _ = weather
    llm.return_value = QUERY.replace("query_weather_forecast", "query_weather")
    result = await agent.handle_task(make_dispatch_task())
    assert not result.error and "visual_response" not in result.metadata
