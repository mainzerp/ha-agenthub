"""Voice socket and admin API recovery with local test doubles."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi import HTTPException

from app.api.routes import voice
from app.api.routes.admin import _voice as admin
from app.voice import recordings
from app.voice.service import SpeakerIdService, TurnAnalysis
from tests.test_voice_ws import _binary, _config, _make_ws, _results, _start, _text


@pytest.fixture
def speaker(monkeypatch):
    engine = SimpleNamespace(model_id="current", status="ready", last_error=None, embed=AsyncMock())
    instance = SpeakerIdService(engine=engine, centroids=Mock(get=AsyncMock(return_value=[])))
    monkeypatch.setattr(voice, "get_speaker_service", lambda: instance)
    monkeypatch.setattr(admin, "get_speaker_service", lambda: instance)
    monkeypatch.setattr(voice, "load_voice_config", AsyncMock(return_value=_config()))
    monkeypatch.setattr(admin, "load_voice_config", AsyncMock(return_value=_config()))
    return instance


@pytest.mark.parametrize(
    "messages,error",
    [
        ([_start(), _start()], "duplicate_start"),
        ([_text({"type": "end"})], "start_required"),
        ([_start(), _text({"type": "x" * voice._MAX_TEXT_FRAME_BYTES})], "message_too_large"),
    ],
)
async def test_bad_control_frame_returns_one_error_and_releases_waiters(speaker, messages, error):
    ws = _make_ws(messages)
    await voice.VoiceTurnSession(ws, speaker).run()
    assert [r["reason"] for r in _results(ws)] == [error]
    ws.close.assert_awaited_once_with(code=1008)
    assert not speaker.store.has("conv-1")


async def test_unsupported_format_reports_once_and_ignores_followup_frames(speaker):
    ws = _make_ws([_start(sample_rate="unknown"), _text({"type": "audio_end"}), _text({"type": "abort"})])
    await voice.VoiceTurnSession(ws, speaker).run()
    assert [r["status"] for r in _results(ws)] == ["unsupported_audio"]
    assert not speaker.store.has("conv-1")
    speaker.engine.embed.assert_not_awaited()


async def test_aborting_during_analysis_cancels_pending_audio_and_releases_turn(speaker, monkeypatch):
    analyzing = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked(*args, **kwargs):
        analyzing.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(speaker, "analyze_turn", blocked)
    ws = _make_ws([])
    frames = [_start(), _binary(b"\x01\x00" * 100), _text({"type": "audio_end"})]

    async def receive():
        if frames:
            return frames.pop(0)
        await asyncio.wait_for(analyzing.wait(), timeout=2)
        return _text({"type": "abort"})

    ws.receive = receive
    await voice.VoiceTurnSession(ws, speaker).run()
    assert cancelled.is_set()
    assert [r["reason"] for r in _results(ws)] == ["aborted"]
    assert not speaker.store.has("conv-1")


async def test_processing_failure_is_visible_to_socket_and_waiting_turn(speaker, monkeypatch):
    analyze = AsyncMock(side_effect=RuntimeError)
    monkeypatch.setattr(speaker, "analyze_turn", analyze)
    ws = _make_ws([{}, _start(), _text({"type": "unknown"}), _text({"type": "end"})])
    await voice.VoiceTurnSession(ws, speaker).run()
    lookup = await speaker.store.pop("conv-1", 0)
    assert lookup.result["reason"] == "processing_failed"
    assert [r["reason"] for r in _results(ws)] == ["processing_failed"]
    analyze.assert_awaited_once()


async def test_cold_start_and_idle_timeout_discard_empty_audio(speaker, monkeypatch):
    speaker.engine.status = "unavailable"
    warmup = Mock()
    monkeypatch.setattr(speaker, "schedule_warm_up", warmup)
    ws = _make_ws([_start(), TimeoutError])
    await voice.VoiceTurnSession(ws, speaker).run()
    warmup.assert_called_once()
    assert [r["reason"] for r in _results(ws)] == ["idle_timeout"]
    assert not speaker.store.has("conv-1")


async def test_enrollment_commit_error_is_reported_to_socket(speaker, monkeypatch):
    speaker.enrollment.arm(8, "Alex")
    analysis = TurnAnalysis(result={"status": "enrolled_sample"}, pending=SimpleNamespace(profile_id=8))
    monkeypatch.setattr(speaker, "analyze_turn", AsyncMock(return_value=analysis))
    monkeypatch.setattr(speaker, "commit_enrollment", AsyncMock(side_effect=RuntimeError))
    ws = _make_ws([_start(), _text({"type": "end"})])
    await voice.VoiceTurnSession(ws, speaker).run()
    assert [r["reason"] for r in _results(ws)] == ["sample_not_stored"]
    assert speaker.enrollment.current()["collected"] == 0


async def test_handshake_disconnect_releases_only_one_of_two_connections(speaker, monkeypatch):
    active = {"10.7.0.1": 1}
    monkeypatch.setattr(voice, "_active_connections", active)
    ws = _make_ws([])
    ws.accept.side_effect = voice.WebSocketDisconnect
    await voice.ws_voice(ws)
    assert active == {"10.7.0.1": 1}


async def test_status_distinguishes_unavailable_recording_count_from_zero(speaker, monkeypatch):
    monkeypatch.setattr(admin, "is_speaker_id_enabled", AsyncMock(return_value=False))
    monkeypatch.setattr(admin.VoiceTurnRepository, "count", AsyncMock(side_effect=OSError))
    status = await admin.voice_status()
    assert status["recorded_turns"] is None
    assert status["engine"] == "ready" and not status["enabled"]


async def test_admin_rename_preserves_enrollment_and_rejects_bad_names(db_repository, speaker):
    await admin.VoiceProfileRepository.create_profile("Taylor")
    profile = await admin.VoiceProfileRepository.create_profile("Alex")
    pid = profile["id"]
    speaker.enrollment.arm(pid, "Alex")
    for value, expected in [("Taylor", 409), (" ", 400)]:
        with pytest.raises(HTTPException) as exc:
            await admin.update_voice_profile(pid, admin.VoiceProfileUpdate(name=value))
        assert exc.value.status_code == expected
    assert speaker.enrollment.current()["name"] == "Alex"
    result = await admin.update_voice_profile(pid, admin.VoiceProfileUpdate(name="Sam"))
    assert result["name"] == speaker.enrollment.current()["name"] == "Sam"
    speaker.centroids.invalidate.assert_called_once()


@pytest.mark.parametrize(
    "failure,code,error",
    [(admin.SpeakerEngineUnavailableError, 503, "engine_unavailable"), (RuntimeError, 500, "embedding_failed")],
)
async def test_old_model_assignment_never_persists_failed_embedding(
    speaker, tmp_path, monkeypatch, failure, code, error
):
    path = tmp_path / "turn.wav"
    path.write_bytes(recordings.encode_wav(b"\x00\x00" * 32000, 16000))
    turn = {
        "duration_s": 2,
        "embedding": np.zeros(2, dtype=np.float32).tobytes(),
        "model": "previous",
        "audio_path": path.name,
    }
    monkeypatch.setattr(admin, "audio_file_path", lambda name: tmp_path / name)
    monkeypatch.setattr(admin, "_require_turn", AsyncMock(return_value=turn))
    monkeypatch.setattr(admin, "_require_profile", AsyncMock(return_value={"name": "Alex"}))
    insert = AsyncMock()
    monkeypatch.setattr(admin.VoiceProfileRepository, "add_sample", insert)
    speaker.engine.embed.side_effect = failure
    response = await admin.assign_voice_turn("turn", admin.VoiceTurnAssign(profile_id=1))
    assert response.status_code == code and json.loads(response.body)["error"] == error
    insert.assert_not_awaited()


async def test_manual_reembed_race_returns_conflict(speaker, monkeypatch):
    monkeypatch.setattr(speaker, "reembed_recordings", AsyncMock(side_effect=admin.ReembedAlreadyRunningError))
    response = await admin.reembed_voice_recordings()
    assert response.status_code == 409 and json.loads(response.body)["error"] == "reembed_running"
