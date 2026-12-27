"""Speaker identification, enrollment and personalization when dependencies fail."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from app.analytics.tracer import SpanCollector
from app.models.agent import TaskContext
from app.voice import service
from app.voice.speaker_engine import SpeakerEngineUnavailableError
from app.voice.vad import SpeechTrim

_RATE = 16000
_PCM = b"\x10\x00" * (_RATE * 2)
_CONFIG = service.VoiceConfig(
    enabled=True,
    threshold=0.55,
    margin=0.05,
    min_duration_s=1,
    min_enroll_duration_s=1,
    wait_ms=500,
    num_threads=2,
    keep_audio=True,
)


@pytest.fixture
def speaker(monkeypatch):
    engine = SimpleNamespace(
        status="ready",
        model_id="local",
        embed=AsyncMock(return_value=np.array([1.0, 0.0], dtype=np.float32)),
        ensure_ready=AsyncMock(return_value=True),
    )
    centroids = Mock(get=AsyncMock(return_value=[]))
    vad = Mock(
        state="ready", trim=AsyncMock(return_value=SpeechTrim(pcm=_PCM, vad=True, speech_s=2)), ensure_ready=AsyncMock()
    )
    instance = service.SpeakerIdService(engine=engine, centroids=centroids, vad=vad)
    monkeypatch.setattr(service, "_service", instance)
    return instance


async def test_invalid_floating_point_settings_and_unset_recording_use_safe_defaults(monkeypatch):
    async def read(key, default):
        return {"voice.speaker_id.threshold": "NaN", "voice.speaker_id.keep_audio": None}.get(key, default)

    monkeypatch.setattr(service.SettingsRepository, "get_value", read)
    config = await service.load_voice_config()
    assert config.threshold == service.VOICE_DEFAULTS["voice.speaker_id.threshold"]
    assert not config.keep_audio


async def test_vad_warmup_failure_does_not_disable_a_usable_speaker_engine(speaker):
    speaker.vad.ensure_ready.side_effect = OSError
    speaker.vad.schedule_warm_up.side_effect = RuntimeError
    assert await speaker.warm_up(num_threads=2)
    speaker.schedule_warm_up()
    speaker.engine.ensure_ready.assert_awaited_once_with(2)
    speaker.engine.ensure_ready.side_effect = RuntimeError
    assert not await speaker.warm_up(num_threads=2)
    assert speaker.vad.ensure_ready.await_count == 2


@pytest.mark.parametrize("enroll", [True, False])
@pytest.mark.parametrize(
    "failure,reason", [("profiles", "profiles_unavailable"), ("embedding", "embedding_failed"), ("unavailable", None)]
)
async def test_failed_analysis_cannot_identify_or_enroll_a_speaker(speaker, enroll, failure, reason):
    if enroll:
        speaker.enrollment.arm(8, "Alex")
    if failure == "profiles":
        speaker.centroids.get.side_effect = OSError
    else:
        speaker.centroids.get.return_value = [Mock()]
        speaker.engine.embed.side_effect = SpeakerEngineUnavailableError if failure == "unavailable" else RuntimeError
    analysis = await speaker.analyze_turn(_PCM, _RATE, _CONFIG)
    assert analysis.pending is None and analysis.rejection is None
    assert analysis.result["status"] == ("unavailable" if failure == "unavailable" else "error")
    assert analysis.result["reason"] == reason
    assert "voice_turn_id" not in analysis.result
    assert analysis.result["ha_user_id"] is None
    if enroll:
        state = speaker.enrollment.current()
        assert state["collected"] == state["rejected"] == 0
    else:
        assert analysis.result["profile_id"] is None


@pytest.mark.parametrize("failure", ["loading", "embedding", "scheduling"])
async def test_no_profile_turn_remains_anonymous_when_recording_cannot_start(speaker, monkeypatch, failure):
    if failure == "loading":
        speaker.engine.status = "loading"
    elif failure == "embedding":
        speaker.engine.embed.side_effect = OSError
    else:
        monkeypatch.setattr(service, "new_turn_id", Mock(side_effect=RuntimeError))
    analysis = await speaker.analyze_turn(_PCM, _RATE, _CONFIG)
    assert analysis.result["status"] == "no_profiles"
    assert "voice_turn_id" not in analysis.result
    assert not speaker._recordings
    if failure == "loading":
        speaker.engine.embed.assert_not_awaited()


async def test_unavailable_consent_check_never_writes_a_recording(speaker, monkeypatch):
    monkeypatch.setattr(service, "is_speaker_id_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(service, "is_keep_audio_enabled", AsyncMock(side_effect=OSError))
    store = AsyncMock()
    monkeypatch.setattr(service, "store_recording", store)
    await speaker.analyze_turn(_PCM, _RATE, _CONFIG)
    await speaker.wait_recordings()
    service.is_keep_audio_enabled.assert_awaited_once()
    store.assert_not_awaited()


async def test_failed_recording_schedule_does_not_undo_committed_enrollment(speaker, monkeypatch):
    speaker.enrollment.arm(8, "Alex", samples=2)
    monkeypatch.setattr(service, "new_turn_id", Mock(side_effect=OSError))
    insert = AsyncMock(return_value=15)
    monkeypatch.setattr(service.VoiceProfileRepository, "add_sample", insert)
    analysis = await speaker.analyze_turn(_PCM, _RATE, _CONFIG)
    assert analysis.pending is not None
    result = await speaker.commit_enrollment(analysis.pending)
    assert result["status"] == "enrolled_sample"
    assert speaker.enrollment.session_samples(8) == [15]
    assert not speaker._recordings
    insert.assert_awaited_once()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_outlier_removed_concurrently_never_rearms_a_finished_session(speaker, monkeypatch, cancelled):
    speaker.enrollment.arm(8, "Alex", samples=1)
    speaker.enrollment.record_sample(8, 15, finish=False)
    monkeypatch.setattr(service.VoiceProfileRepository, "list_samples", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "find_session_outlier", Mock(return_value=(15, 0.1)))

    async def remove(profile_id, sample_id):
        assert (profile_id, sample_id) == (8, 15)
        if cancelled:
            speaker.enrollment.cancel()
        return cancelled

    monkeypatch.setattr(service.VoiceProfileRepository, "delete_sample", remove)
    await speaker._review_session(8, "local", 0.7)
    assert speaker.enrollment.current() is None
    assert speaker.centroids.invalidate.call_count == int(cancelled)


async def test_background_recording_failures_drain_without_deleting_unrelated_files(speaker, monkeypatch):
    delete = AsyncMock(side_effect=OSError)
    unlink = AsyncMock()
    monkeypatch.setattr(service.VoiceTurnRepository, "delete_turn", delete)
    monkeypatch.setattr(service, "delete_audio_files", unlink)
    speaker.discard_recording("turn")
    await speaker.wait_recordings()
    delete.assert_awaited_once_with("turn")
    unlink.assert_not_awaited()
    monkeypatch.setattr(service, "spawn", Mock(side_effect=RuntimeError))
    speaker.link_recording_trace("turn", "trace")
    assert not speaker._links


async def test_turn_reset_clears_speaker_history_and_releases_waiters(speaker):
    speaker.store.record_recent({"status": "identified", "profile_id": 1})
    token = speaker.store.begin("room")
    assert service.has_pending_speaker("room")
    assert not service.has_pending_speaker(None)
    lookup = asyncio.create_task(speaker.store.pop("room", 30))
    await asyncio.sleep(0)
    speaker.store.reset()
    outcome = await asyncio.wait_for(lookup, timeout=2)
    assert outcome.found and not outcome.timed_out and outcome.result is None
    assert not speaker.store.recent() and not service.has_pending_speaker("room")
    assert not speaker.store.resolve("room", token, {"profile_id": 1})


async def test_failed_enrollment_lookup_discards_entry_but_propagates_cancellation(speaker, monkeypatch):
    token = speaker.store.begin("room", enrollment=True)
    monkeypatch.setattr(speaker.store, "pop", AsyncMock(side_effect=[OSError, asyncio.CancelledError]))
    result = await service.consume_enrollment_turn("room")
    assert result.outcome == "unknown"
    assert not speaker.store.resolve("room", token, {"status": "enrolled_sample"})
    with pytest.raises(asyncio.CancelledError):
        await service.consume_enrollment_turn("room")


async def test_lookup_failure_cannot_leak_identity_to_personalization_or_routing(speaker, monkeypatch):
    monkeypatch.setattr(service, "load_voice_config", AsyncMock(return_value=_CONFIG))
    monkeypatch.setattr(speaker.store, "pop", AsyncMock(side_effect=RuntimeError))
    task = SimpleNamespace(context=TaskContext(user_id="session"))
    pending = service.PendingSpeakerLookup(speaker, task, "room", None)
    assert await pending.wait_ha_user_id() is None
    assert await pending.peek_profile_id(0) is None
    await pending.join()
    assert task.context.speaker is None and task.context.user_id == "session"


@pytest.mark.parametrize("method", ["wait_ha_user_id", "peek_profile_id"])
async def test_cancelled_identity_peek_leaves_lookup_available_for_dispatch(speaker, monkeypatch, method):
    token = speaker.store.begin("room")
    monkeypatch.setattr(service, "load_voice_config", AsyncMock(return_value=_CONFIG))
    task = SimpleNamespace(context=TaskContext())
    pending = service.PendingSpeakerLookup(speaker, task, "room", None)
    peek = pending.wait_ha_user_id() if method == "wait_ha_user_id" else pending.peek_profile_id(1)
    waiter = asyncio.create_task(peek)
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert pending.pending
    assert speaker.store.resolve("room", token, {"status": "identified", "profile_id": 7, "name": "Alex"})
    await pending.join()
    assert task.context.speaker.profile_id == 7


async def test_discarded_lookup_is_traced_without_attaching_identity(speaker, monkeypatch):
    monkeypatch.setattr(service, "load_voice_config", AsyncMock(return_value=_CONFIG))
    task = SimpleNamespace(context=TaskContext())
    collector = SpanCollector("test", source="ha")
    pending = service.PendingSpeakerLookup(speaker, task, "absent", collector)
    await pending.join()
    assert collector._spans[0]["metadata"]["status"] == "discarded"
    assert task.context.speaker is None


async def test_malformed_result_cannot_replace_the_session_identity(speaker, monkeypatch):
    monkeypatch.setattr(service, "load_voice_config", AsyncMock(return_value=_CONFIG))
    token = speaker.store.begin("room")
    speaker.store.resolve("room", token, {"status": "identified", "profile_id": "invalid"})
    task = SimpleNamespace(context=TaskContext(user_id="session"))
    pending = service.PendingSpeakerLookup(speaker, task, "room", None)
    await pending.join()
    assert task.context.speaker is None and task.context.user_id == "session"
