"""Speaker outcome counts join only exact HA traces from requested devices."""

import pytest

from app.db.repositories.trace import TraceSpanRepository, TraceSummaryRepository
from app.db.schema import get_db_write

pytestmark = pytest.mark.asyncio


async def _trace(trace: str, device: str | None, source: str = "ha") -> None:
    await TraceSummaryRepository.create(
        {"trace_id": trace, "conversation_id": "shared", "source": source, "device_id": device}
    )


async def _span(trace: str, result: object, *, name: str = "speaker_id", agent: str = "orchestrator") -> None:
    await TraceSpanRepository.insert(
        trace,
        name,
        "2026-01-01 10:00:00",
        1.0,
        agent_id=agent,
        metadata={"status": result, "speaker_name": "Private", "profile_id": 9},
    )


async def test_exact_origin_window_and_outcome_counts(db_repository, monkeypatch):
    monkeypatch.setattr("app.db.repositories.trace._ACTIVITY_DEVICE_CHUNK", 1)
    for i, status in enumerate(("identified", "unknown", "too_short", "timeout", "unavailable", "error", "discarded")):
        await _trace(str(i), "kitchen")
        await _span(str(i), status)
    await _trace("office", "office")
    await _span("office", "unknown")
    await _span("office", "identified")
    await _span("office", "identified")
    await _trace("old", "office")
    await _span("old", "no_profiles")
    async with get_db_write() as db:
        await db.execute("UPDATE trace_summary SET created_at = datetime('now', '-10 days') WHERE trace_id = 'old'")
    for trace, device, source in (("chat", "kitchen", "chat"), ("other", "other", "ha"), ("missing", None, "ha")):
        await _trace(trace, device, source)
        await _span(trace, "unknown")
    counts = await TraceSummaryRepository.speaker_results_by_device(["kitchen", "office", "office", "", "empty"])
    assert counts == {
        "kitchen": {"identified": 1, "unknown": 1, "too_short": 1, "timeout": 1, "other": 3},
        "office": {"identified": 1, "unknown": 0, "too_short": 0, "timeout": 0, "other": 0},
    }
    wider = await TraceSummaryRepository.speaker_results_by_device(["office"], days=14)
    assert wider["office"]["other"] == 1
    assert await TraceSummaryRepository.speaker_results_by_device([]) == {}


async def test_missing_malformed_and_enrollment_spans_do_not_count(db_repository):
    await _trace("no-spans", "office")
    await _trace("wrong", "kitchen")
    await _span("wrong", "identified", agent="other")
    await _span("wrong", "identified", name="other")
    for i, status in enumerate(("enrolled_sample", "rejected_sample", "enrolled", "", None, 1, ["identified"])):
        await _trace(str(i), "kitchen")
        await _span(str(i), status)
    await _trace("invalid", "kitchen")
    await _span("invalid", "identified")
    async with get_db_write() as db:
        await db.execute("UPDATE trace_spans SET metadata = ? WHERE trace_id = 'invalid'", ("{broken",))
    assert await TraceSummaryRepository.speaker_results_by_device(["kitchen", "office"]) == {}
