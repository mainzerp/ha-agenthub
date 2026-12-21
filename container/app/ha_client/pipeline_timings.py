"""Extract per-device stage timings from Home Assistant Assist debug events."""

from datetime import UTC, datetime, timedelta
from typing import Any

_STAGES = ("stt", "intent", "tts")
_BOUNDARIES = {f"{stage}-{edge}" for stage in ("run", *_STAGES) for edge in ("start", "end")}


def _utc_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        stamp = datetime.fromisoformat(raw)
        return stamp.astimezone(UTC) if stamp.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _visible_device(run: dict, intent: dict, satellites: dict[str, str]) -> str | None:
    """Never fall back to a device ID when a supplied satellite is hidden or contradictory."""
    satellite = run.get("satellite_id")
    intent_satellite = intent.get("satellite_id")
    if satellite is None:
        satellite = intent_satellite
    elif intent_satellite is not None and intent_satellite != satellite:
        return None

    device = intent.get("device_id")
    if satellite is not None:
        if not isinstance(satellite, str) or not satellite:
            return None
        mapped = satellites.get(satellite)
        if device is not None and device != mapped:
            return None
        device = mapped
    elif device not in satellites.values():
        return None
    if not isinstance(device, str) or not device:
        return None
    if run.get("device_id") is not None and run["device_id"] != device:
        return None
    return device


def _after_speech(times: dict[str, datetime], markers: dict[str, datetime | None]) -> dict[str, float | None]:
    """Measure from HA's speech-end notification using only the event clock."""
    elapsed: dict[str, float | None] = {"vad_to_stt_ms": None, "vad_to_stream_ms": None, "vad_to_tts_end_ms": None}
    vad = markers.get("vad")
    if vad is None or not times["stt-start"] <= vad <= times["stt-end"]:
        return elapsed

    ms = timedelta(milliseconds=1)
    elapsed["vad_to_stt_ms"] = (times["stt-end"] - vad) / ms
    stream = markers.get("stream")
    if stream is not None and times["stt-end"] <= times["intent-start"] <= stream <= times["intent-end"]:
        elapsed["vad_to_stream_ms"] = (stream - vad) / ms
    if "tts-end" in times and times["stt-end"] <= times["tts-end"]:
        elapsed["vad_to_tts_end_ms"] = (times["tts-end"] - vad) / ms
    return elapsed


def parse_pipeline_run(events: object, satellites: dict[str, str]) -> dict[str, Any] | None:
    """Return measured stage durations for one completed, error-free run on a visible satellite.

    STT includes audio capture. TTS ends at HA's audio result, before any playback acknowledgement.
    Only the device ID, UTC start time and durations leave this parser.
    """
    if not isinstance(events, list):
        return None
    times: dict[str, datetime] = {}
    starts: dict[str, dict] = {}
    markers: dict[str, datetime | None] = {}
    previous = None
    for event in events:
        if not isinstance(event, dict):
            return None
        kind = event.get("type")
        # A pipeline timeout can report an error *after* run-end.
        if not isinstance(kind, str) or kind == "error":
            return None
        if kind == "stt-vad-end":
            # data.timestamp is an offset in the recording. Repeated markers are ambiguous.
            valid = "vad" not in markers and "stt-start" in times and "stt-end" not in times
            markers["vad"] = _utc_timestamp(event.get("timestamp")) if valid else None
        elif kind == "intent-progress" and "stream" not in markers:
            if "intent-start" not in times or "intent-end" in times:
                continue
            data = event.get("data")
            if isinstance(data, dict) and data.get("tts_start_streaming") is True:
                markers["stream"] = _utc_timestamp(event.get("timestamp"))
        if kind not in _BOUNDARIES:
            continue
        if kind in times or "run-end" in times or (not times and kind != "run-start"):
            return None
        if kind.endswith("-end") and kind.removesuffix("-end") + "-start" not in times:
            return None
        stamp = _utc_timestamp(event.get("timestamp"))
        if stamp is None or (previous is not None and stamp < previous):
            return None
        previous = times[kind] = stamp
        if kind in ("run-start", "intent-start"):
            data = event.get("data")
            if data is not None and not isinstance(data, dict):
                return None
            starts[kind] = data or {}

    if "run-end" not in times:
        return None
    device = _visible_device(starts["run-start"], starts.get("intent-start", {}), satellites)
    if not device:
        return None
    durations: dict[str, float | None] = {}
    for stage in _STAGES:
        start = times.get(f"{stage}-start")
        end = times.get(f"{stage}-end")
        if (start is None) != (end is None):
            return None
        durations[f"{stage}_ms"] = (end - start) / timedelta(milliseconds=1) if start and end else None
    if all(value is None for value in durations.values()):
        return None
    durations.update(_after_speech(times, markers))
    return {"device_id": device, "started_at": times["run-start"].isoformat(timespec="microseconds"), **durations}
