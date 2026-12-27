"""Dashboard streams must recover after a missed tick and release disconnected clients."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.api.routes import sse


@pytest.fixture(autouse=True)
def isolated_broker(monkeypatch):
    monkeypatch.setattr(sse, "_brokers", {})
    monkeypatch.setattr(sse, "_topic_loops", {})


@pytest.mark.parametrize("topic", ["health", "timers", "traces", "overview"])
async def test_dashboard_tick_recovers_delivers_and_stops_on_cancellation(topic, monkeypatch, caplog):
    response = await getattr(sse, f"{topic}_stream")(request=None)
    assert response.media_type == "text/event-stream"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["cache-control"] == "no-cache"
    publish = sse._publish
    sent = []

    async def flaky_send(channel, payload):
        sent.append(channel)
        if len(sent) == 1:
            raise OSError("transient failure")
        if len(sent) == 2:
            await publish(channel, payload)
            return
        raise asyncio.CancelledError

    # Skip only the ticker delays. The stream still consumes a real queue.
    clock = SimpleNamespace(
        sleep=AsyncMock(), CancelledError=asyncio.CancelledError, get_event_loop=asyncio.get_running_loop
    )
    with monkeypatch.context() as m:
        m.setattr(sse, "asyncio", clock)
        m.setattr(sse, "_publish", flaky_send)
        with pytest.raises(asyncio.CancelledError):
            await getattr(sse, f"_{topic}_ticker")(None)
    assert sent == [topic] * 3
    assert f"{topic} ticker error" in caplog.text
    event = await asyncio.wait_for(anext(response.body_iterator), 1)
    await response.body_iterator.aclose()
    assert event.startswith(f"event: {topic}\ndata: ")
    assert json.loads(event.split("data: ", 1)[1])["t"] == topic
    assert not sse._brokers[topic]


async def test_keepalive_and_closing_one_subscriber_leave_the_other_connected():
    first = await sse._subscribe("health")
    second = await sse._subscribe("health")
    stream = sse._sse_generator(first, "health", keepalive_interval=0)
    assert await anext(stream) == ": keep-alive\n\n"
    await stream.aclose()
    await sse._publish("health", {"ready": True})
    assert first.empty()
    assert json.loads(second.get_nowait()) == {"ready": True}


async def test_activity_published_from_worker_is_delivered_on_subscriber_loop():
    sse.publish_activity({"before": "subscribe"})
    queue = await sse._subscribe(sse.ACTIVITY_TOPIC)
    await asyncio.to_thread(sse.publish_activity, {"turn": 1})
    assert json.loads(await asyncio.wait_for(queue.get(), 1)) == {"turn": 1}
    sse._topic_loops.clear()
    sse.publish_activity({"turn": 2})
    assert queue.empty()


async def test_ticker_errors_are_reported_with_task_name(caplog):
    async def broken():
        raise RuntimeError("ticker failed")

    task = asyncio.create_task(broken(), name="health-ticker")
    await asyncio.gather(task, return_exceptions=True)
    sse._log_task_exception(task)
    assert "health-ticker" in caplog.text
    assert "ticker failed" in caplog.text
