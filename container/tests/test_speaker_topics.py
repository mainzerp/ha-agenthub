"""Speaker continuity is limited to recent informational exchanges."""

import time
from unittest.mock import AsyncMock

import pytest

from app.agents.speaker_topics import SpeakerTopics
from app.models.agent import SpeakerContext, TaskContext

pytestmark = pytest.mark.asyncio


def _ctx(device="left", **kwargs):
    return TaskContext(source="ha", device_id=device, **kwargs)


def _record(topics, *, agent="general-agent", action=None, complete=True, conversation_id=None, **kwargs):
    speaker = SpeakerContext(status="identified", profile_id=3, name="Alice", ha_user_id="owner")
    ctx = _ctx(speaker=speaker, **kwargs)
    topics.record(
        ctx,
        "Prior topic",
        "Prior answer",
        agent_id=agent,
        action=action,
        complete=complete,
        conversation_id=conversation_id,
    )


@pytest.mark.parametrize("profile", [None, 4, True, "3"])
async def test_profile_required_even_for_same_ha_user(profile):
    topics = SpeakerTopics()
    _record(topics, user_id="owner")
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = profile
    assert await topics.lookup(_ctx("right", user_id="owner"), lookup, []) is None


async def test_voice_account_conflicts_and_unidentified_source():
    topics = SpeakerTopics()
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = 3
    topics.record(_ctx(), "Q", "A", agent_id="general-agent", action=None, complete=True)
    assert await topics.lookup(_ctx("right"), lookup, []) is None
    _record(topics, user_id="other")
    assert await topics.lookup(_ctx("right", user_id="other"), lookup, []) is None
    lookup.peek_profile_id.assert_not_awaited()
    _record(topics, user_id="owner")
    lookup.wait_ha_user_id.return_value = "other"
    assert await topics.lookup(_ctx("right", user_id="owner"), lookup, []) is None
    assert await topics.lookup(_ctx("right", user_id="other"), lookup, []) is None


async def test_same_device_requires_distinct_known_sessions_and_no_local_turns():
    topics = SpeakerTopics()
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = 3
    lookup.wait_ha_user_id.return_value = "owner"
    ctx = _ctx(user_id="owner")
    _record(topics, user_id="owner")
    assert await topics.lookup(ctx, lookup, [], conversation_id="new") is None
    _record(topics, user_id="owner", conversation_id="old")
    for cid in (None, "", "old"):
        assert await topics.lookup(ctx, lookup, [], conversation_id=cid) is None
    for ts in (time.time(), time.time() - 180):
        assert await topics.lookup(ctx, lookup, [{"ts": ts}], conversation_id="new") is None
    hint = await topics.lookup(ctx, lookup, [], conversation_id="new")
    assert (hint.question, hint.answer) == ("Prior topic", "Prior answer")
    assert await topics.lookup(_ctx(user_id="other"), lookup, [], conversation_id="new") is None
    assert await topics.lookup(_ctx(), lookup, [], conversation_id="new") is None
    lookup.peek_profile_id.return_value = 4
    assert await topics.lookup(ctx, lookup, [], conversation_id="new") is None
    lookup.peek_profile_id.return_value = None
    assert await topics.lookup(ctx, lookup, [], conversation_id="new") is None


async def test_no_local_followup_or_missing_device():
    topics = SpeakerTopics()
    _record(topics)
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = 3
    for ctx in (
        _ctx("right", pending_question="Which room?"),
        _ctx("right", is_followup=True),
        _ctx("right", injection_detected=True),
        _ctx(None),
        TaskContext(source="api", device_id="right"),
        TaskContext(source="ai_task", device_id="right"),
    ):
        assert await topics.lookup(ctx, lookup, []) is None
    assert await topics.lookup(_ctx("right"), lookup, [{"ts": time.time()}]) is None
    lookup.peek_profile_id.assert_not_awaited()
    assert await topics.lookup(_ctx("left"), lookup, []) is None
    assert await topics.lookup(_ctx("right"), None, []) is None
    assert (await topics.lookup(_ctx("right"), lookup, [])).question == "Prior topic"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"agent": "media-agent"},
        {"agent": "send-agent"},
        {"agent": "calendar-agent"},
        {"agent": "climate-agent", "action": {"action": "set_temperature", "success": True}},
        {"agent": "climate-agent", "action": {"action": "query_weather", "success": False}},
        {"agent": "climate-agent", "action": {"action": "query_weather", "success": True, "multi_action": True}},
        {"complete": False},
        {"pending_question": "Which?"},
        {"injection_detected": True},
    ],
)
async def test_excluded_turn_does_not_leave_an_older_topic_active(kwargs):
    topics = SpeakerTopics()
    _record(topics)
    _record(topics, **kwargs)
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = 3
    assert await topics.lookup(_ctx("right"), lookup, []) is None


async def test_expiry_is_five_minutes_without_refresh_on_read(monkeypatch):
    clock = 0.0
    monkeypatch.setattr("app.agents.speaker_topics.time", type("Clock", (), {"monotonic": lambda: clock}))
    topics = SpeakerTopics()
    _record(topics, agent="climate-agent", action={"action": "query_weather_forecast", "success": True})
    lookup = AsyncMock()
    lookup.peek_profile_id.return_value = 3
    clock = 299.0
    hint = await topics.lookup(_ctx("right"), lookup, [])
    assert hint.answer == "Prior answer"
    clock = 300.0
    assert await topics.lookup(_ctx("right"), lookup, []) is None
    lookup.peek_profile_id.assert_awaited_once_with(0.2)
