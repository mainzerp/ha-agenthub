"""Only visible, useful inputs reach the wake composer for an alarm's origin."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.agents import wake_briefing as briefing
from app.db.repository import CalendarEntitySettingsRepository

_ALARM = {
    "alarm_name": "Early start",
    "origin_device_id": "satellite-1",
    "origin_area": "hall",
    "language": "de",
    "scheduled_for_epoch": 0,
}
_FALLBACK = "Alarm 'Early start' has triggered."


@pytest.fixture
def env(monkeypatch):
    values = {f"wake_briefing.sources.{source}": False for source in ("date", "weather", "news", "sensors", "calendar")}
    settings = SimpleNamespace(get_value=AsyncMock(side_effect=values.get))
    dispatcher = AsyncMock()
    ha = AsyncMock()
    entries = {
        eid: SimpleNamespace(entity_id=eid, friendly_name="Temperature" if eid == "sensor.outdoor" else eid)
        for eid in ["calendar.private", "calendar.shared", "calendar.extra", "calendar.unrelated", "sensor.outdoor"]
    }
    index = SimpleNamespace(get_by_id=entries.get, list_entries=Mock(return_value=list(entries.values())))
    enabled = AsyncMock(return_value=[])
    universal = AsyncMock(return_value=[])
    monkeypatch.setattr(CalendarEntitySettingsRepository, "get_enabled_entity_ids", enabled)
    monkeypatch.setattr(CalendarEntitySettingsRepository, "get_universal_entity_ids", universal)
    visible = AsyncMock(
        side_effect=lambda agent, items, index: [item for item in items if not item.entity_id.endswith(".private")]
    )
    monkeypatch.setattr(briefing, "filter_visible_results", visible)
    model = AsyncMock(return_value={"model": " local-model "})
    monkeypatch.setattr(briefing.AgentConfigRepository, "get", model)
    complete = AsyncMock(return_value="Briefing")
    monkeypatch.setattr(briefing, "complete", complete)

    async def compose(**payload):
        return await briefing.compose_wake_briefing(
            dispatcher, {**_ALARM, **payload}, ha_client=ha, entity_index=index, settings_repo=settings
        )

    return SimpleNamespace(
        compose=compose,
        values=values,
        dispatcher=dispatcher,
        ha=ha,
        index=index,
        enabled=enabled,
        universal=universal,
        visible=visible,
        model=model,
        complete=complete,
    )


async def test_calendar_extras_and_sensors_respect_visibility_before_fetch_and_before_composition(env):
    env.values.update(
        {
            "wake_briefing.sources.calendar": True,
            "wake_briefing.sources.sensors": True,
            "wake_briefing.sensor_entities": json.dumps(
                [" sensor.outdoor ", "", "sensor.private", "sensor.bad", "sensor.empty", "sensor.error"]
            ),
        }
    )
    env.enabled.return_value = ["calendar.shared", "calendar.private"]
    env.universal.return_value = ["calendar.shared"]
    env.ha.get_calendar_events.return_value = [
        None,
        {},
        {"summary": " Visit ", "start_date_time": "2030-01-03T08:30:00Z"},
    ]
    env.ha.get_state.side_effect = {
        "sensor.bad": None,
        "sensor.empty": {"state": "unknown"},
        "sensor.error": {"state": "unavailable"},
        "sensor.outdoor": {
            "state": " 7 ",
            "attributes": {"friendly_name": "Legacy name", "unit_of_measurement": " C "},
        },
    }.get
    result = await env.compose(calendar_entity_ids=[" calendar.extra ", "calendar.private", ""])
    assert result == "Briefing"
    env.index.list_entries.assert_called_once_with(domains={"calendar"})
    assert [c.args[0] for c in env.ha.get_calendar_events.await_args_list] == ["calendar.extra", "calendar.shared"]
    assert env.ha.get_state.await_args_list == [
        call("sensor.bad"),
        call("sensor.empty"),
        call("sensor.error"),
        call("sensor.outdoor"),
    ]
    assert env.visible.await_count == 2
    assert all(c.args[0] == "wake-briefing-composer" and c.args[2] is env.index for c in env.visible.await_args_list)
    env.model.assert_awaited_once_with("general-agent")
    kwargs = env.complete.await_args.kwargs
    assert kwargs["model"] == "local-model" and kwargs["agent_id"] == "wake-briefing-composer"
    system, user = kwargs["messages"]
    assert "User language: de." in system["content"]
    assert json.loads(user["content"]) == {
        "calendar": [
            {"entity_id": eid, "summary": "Visit", "start": "2030-01-03T08:30:00Z"}
            for eid in ("calendar.extra", "calendar.shared")
        ],
        "sensors": [{"entity_id": "sensor.outdoor", "friendly_name": "Temperature", "state": "7", "unit": "C"}],
    }


@pytest.mark.parametrize("configured", [None, "{bad", "{}", '["  "]'])
async def test_invalid_sensor_settings_and_empty_calendar_do_not_trigger_fabricated_briefing(env, configured):
    env.values.update(
        {
            "wake_briefing.sources.sensors": True,
            "wake_briefing.sources.calendar": True,
            "wake_briefing.sensor_entities": configured,
        }
    )
    assert await env.compose() == _FALLBACK
    env.ha.get_state.assert_not_awaited()
    env.ha.get_calendar_events.assert_not_awaited()
    env.complete.assert_not_awaited()


@pytest.mark.parametrize("enabled", [False, True])
async def test_disabled_briefing_or_no_enabled_sources_only_rings_alarm(env, enabled):
    env.values.update({"wake_briefing.enabled": enabled, "wake_briefing.sources.news": not enabled})
    assert await env.compose() == _FALLBACK
    env.dispatcher.dispatch.assert_not_awaited()
    env.complete.assert_not_awaited()


async def test_weather_failure_preserves_news_and_utc_date_with_origin_and_separate_conversations(env):
    env.values.update(
        {
            "wake_briefing.enabled": None,
            "wake_briefing.sources.date": True,
            "wake_briefing.sources.news": True,
            "wake_briefing.sources.weather": True,
            "wake_briefing.news_count": "invalid",
            "wake_briefing.news_query": "Local news?",
        }
    )

    def dispatch(request):
        if request.id.endswith("-weather"):
            raise TimeoutError
        return {"speech": " Headlines "}

    env.dispatcher.dispatch.side_effect = dispatch
    result = await env.compose(timezone="Invalid/Zone")
    assert result == "Briefing"
    requests = [c.args[0] for c in env.dispatcher.dispatch.await_args_list]
    assert len(requests) == 2 and requests[0].id != requests[1].id
    for request in requests:
        assert request.params["agent_id"] == "orchestrator"
        task = request.params["task"]
        assert task.conversation_id == request.id
        assert task.context.source == "background" and task.context.language == "de"
        assert task.context.device_id == "satellite-1" and task.context.area_id == "hall"
    assert any(request.params["task"].description == "Local news? Return 3 concise headlines." for request in requests)
    facts = json.loads(env.complete.await_args.kwargs["messages"][1]["content"])
    assert facts["news"] == "Headlines" and "weather" not in facts
    assert facts["date"] == "1970-01-01" and facts["time"] == "00:00"


async def test_failed_permissions_lookup_removes_both_private_sources_and_preserves_the_date(env):
    env.values.update(
        {
            "wake_briefing.sources.calendar": True,
            "wake_briefing.sources.date": True,
            "wake_briefing.sources.sensors": True,
            "wake_briefing.sensor_entities": '["sensor.private"]',
        }
    )
    env.visible.side_effect = OSError("rules unavailable")
    assert await env.compose(calendar_entity_ids=["calendar.private"]) == "Briefing"
    env.ha.get_calendar_events.assert_not_awaited()
    env.ha.get_state.assert_not_awaited()
    facts = json.loads(env.complete.await_args.kwargs["messages"][1]["content"])
    assert set(facts) == {"date", "weekday", "time"}


async def test_cancelled_composition_is_not_replaced_with_an_alarm(env):
    env.values["wake_briefing.sources.date"] = True
    env.complete.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await env.compose()
    env.complete.assert_awaited_once()
