"""Assist pipeline timings come from measured event pairs on visible satellites."""

import pytest

from app.ha_client.pipeline_timings import parse_pipeline_run

SATELLITE = "assist_satellite.study"
DEVICES = {SATELLITE: "study", "assist_satellite.hall": "hall"}
START = "2026-03-05T07:00:00Z"


def _event(kind, timestamp=START, **data):
    return {"type": kind, "timestamp": timestamp, "data": data or None}


def test_pipeline_measures_stage_pairs_without_returning_private_payloads():
    events = [
        _event("run-start", "2026-03-05T08:00:00+01:00", satellite_id=SATELLITE, pipeline="private"),
        _event("stt-start", engine="stt.example", metadata={"sample_rate": 16000}),
        _event("stt-vad-start", milliseconds=170),
        _event("stt-vad-end", milliseconds=500),
        _event("stt-end", "2026-03-05T07:00:01.123456Z", stt_output={"text": "private"}),
        _event(
            "intent-start", "2026-03-05T07:00:02Z", satellite_id=SATELLITE, device_id="study", intent_input="private"
        ),
        _event("intent-progress", "2026-03-05T07:00:02.03Z", chat_log_delta={"content": "private"}),
        _event("intent-end", "2026-03-05T07:00:02.3Z", intent_output={"conversation_id": "private"}),
        _event("tts-start", "2026-03-05T07:00:03Z", tts_input="private"),
        _event("tts-end", "2026-03-05T07:00:03.050Z", tts_output={"token": "private", "url": "private"}),
        _event("run-end", "2026-03-05T07:00:04Z"),
    ]
    assert parse_pipeline_run(events, DEVICES) == {
        "device_id": "study",
        "started_at": "2026-03-05T07:00:00.000000+00:00",
        "stt_ms": 1123.456,
        "intent_ms": 300.0,
        "tts_ms": 50.0,
    }


@pytest.mark.parametrize(
    ("run", "intent"),
    [
        ({"satellite_id": SATELLITE}, {}),
        ({"satellite_id": SATELLITE}, {"satellite_id": None}),
        ({"satellite_id": None}, {"satellite_id": SATELLITE}),
        ({}, {"device_id": "study"}),
    ],
)
def test_intent_only_keeps_measured_zero_and_missing_stages(run, intent):
    events = [_event("run-start", **run), _event("intent-start", **intent), _event("intent-end"), _event("run-end")]
    assert parse_pipeline_run(events, DEVICES) == {
        "device_id": "study",
        "started_at": "2026-03-05T07:00:00.000000+00:00",
        "stt_ms": None,
        "intent_ms": 0.0,
        "tts_ms": None,
    }


@pytest.mark.parametrize(
    ("run", "intent"),
    [
        ({}, {}),
        ({"device_id": "study"}, {}),
        ({}, {"device_id": "unlisted"}),
        ({"satellite_id": "assist_satellite.hidden"}, {"device_id": "study"}),
        ({"satellite_id": SATELLITE}, {"device_id": "hall"}),
        ({"satellite_id": SATELLITE}, {"satellite_id": "assist_satellite.hall"}),
        ({"satellite_id": SATELLITE}, {"satellite_id": "assist_satellite.hidden"}),
        ({"satellite_id": []}, {"device_id": "study"}),
        ({"satellite_id": ""}, {"device_id": "study"}),
    ],
)
def test_hidden_missing_and_conflicting_origins_are_rejected(run, intent):
    events = [_event("run-start", **run), _event("intent-start", **intent), _event("intent-end"), _event("run-end")]
    assert parse_pipeline_run(events, DEVICES) is None


@pytest.mark.parametrize("stage", ["stt", "tts"])
def test_single_audio_stage_can_be_measured_without_intent(stage):
    events = [
        _event("run-start", satellite_id=SATELLITE),
        {"type": "unknown-event"},
        _event(f"{stage}-start"),
        _event(f"{stage}-end"),
        _event("run-end"),
    ]
    result = parse_pipeline_run(events, DEVICES)
    assert result is not None and result[f"{stage}_ms"] == 0.0


@pytest.mark.parametrize(
    "stages",
    [
        [],
        [_event("stt-start")],
        [_event("tts-end")],
        [_event("tts-end"), _event("tts-start")],
        [_event("stt-start"), _event("stt-end"), _event("error")],
        [_event("stt-start"), _event("stt-end"), _event("stt-start"), _event("stt-end")],
        [_event("tts-start", "2026-03-05T07:00:02Z"), _event("tts-end")],
        [_event("tts-start", "2026-03-05T07:00:00"), _event("tts-end")],
        [_event("tts-start", "invalid"), _event("tts-end")],
        [_event("tts-start", None), _event("tts-end")],
        [{"type": []}],
        [None],
    ],
)
def test_invalid_or_unmeasured_runs_are_ignored(stages):
    events = [_event("run-start", satellite_id=SATELLITE), *stages, _event("run-end")]
    assert parse_pipeline_run(events, DEVICES) is None


def test_end_before_start_is_rejected_even_with_increasing_timestamps():
    events = [
        _event("run-start", satellite_id=SATELLITE),
        _event("intent-end", "2026-03-05T07:00:01Z"),
        _event("intent-start", "2026-03-05T07:00:02Z"),
        _event("run-end", "2026-03-05T07:00:03Z"),
    ]
    assert parse_pipeline_run(events, DEVICES) is None


def test_incomplete_run_and_late_timeout_are_ignored():
    events = [_event("run-start", satellite_id=SATELLITE), _event("stt-start"), _event("stt-end")]
    assert parse_pipeline_run(events, DEVICES) is None
    assert parse_pipeline_run([*events, _event("run-end"), _event("error", code="timeout")], DEVICES) is None
    assert parse_pipeline_run({"events": events}, DEVICES) is None
