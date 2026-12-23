"""Synthetic microphone variation exercises shared profiles, without measuring hardware accuracy."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.analytics.tracer import SpanCollector
from app.db.repository import VoiceProfileRepository
from app.models.agent import TaskContext
from app.voice import service as voice_service
from app.voice.service import SpeakerIdService, VoiceConfig, attach_speaker_to_task
from app.voice.vad import untrimmed
from tests.helpers import make_ingress_task


def _sample(profile_id, name, vector):
    return {
        "profile_id": profile_id,
        "name": name,
        "ha_user_id": f"ha-{name}",
        "embedding": np.array(vector, dtype=np.float32).tobytes(),
        "dim": len(vector),
    }


@pytest.mark.asyncio
async def test_two_microphones_share_a_profile_without_reusing_identity_on_uncertain_turns(monkeypatch):
    # The first two samples model opposite microphone biases. Each probe would
    # miss the opposite sample alone, but both match the common centroid.
    samples = [_sample(1, "Anna", [1, 0.5]), _sample(1, "Anna", [1, -0.5]), _sample(2, "Ben", [0, 1])]
    load = AsyncMock(return_value=samples)
    monkeypatch.setattr(VoiceProfileRepository, "list_samples_for_model", load)
    config = VoiceConfig(
        enabled=True, threshold=0.55, margin=0.15, min_duration_s=1, min_enroll_duration_s=2, wait_ms=500, num_threads=2
    )
    engine = SimpleNamespace(model_id="synthetic", status="ready", embed=AsyncMock())
    service = SpeakerIdService(engine=engine, vad=SimpleNamespace(trim=AsyncMock(side_effect=untrimmed)))
    monkeypatch.setattr(voice_service, "_service", service)
    monkeypatch.setattr(voice_service, "load_voice_config", AsyncMock(return_value=config))

    async def turn(device, vector, status, seconds=2):
        engine.embed.return_value = np.array(vector, dtype=np.float32)
        cid = f"session-{device}"
        token = service.store.begin(cid)
        result = await service.process_turn(bytes(int(16000 * 2 * seconds)), 16000, config)
        assert not result.get("voice_turn_id")
        service.store.resolve(cid, token, result)
        task = make_ingress_task("Play radio", cid, TaskContext(source="ha", device_id=device))
        collector = SpanCollector(f"{device}-{status}", source="ha")
        await attach_speaker_to_task(task, cid, collector)
        spans = [s for s in collector.get_spans() if s["span_name"] == "speaker_id"]
        assert [s["metadata"]["status"] for s in spans] == [status]
        assert task.context.device_id == device and task.context.user_id is None
        return task.context.speaker

    kitchen = await turn("kitchen", [1, 0.75], "identified")
    office = await turn("office", [1, -0.75], "identified")
    assert kitchen == office
    assert kitchen.profile_id == 1 and kitchen.ha_user_id == "ha-Anna"
    # An equal score for both profiles and a short follow-up must each leave
    # the speaker unset, even on a previously identified device and session.
    assert await turn("office", [1, 1], "unknown") is None
    assert await turn("kitchen", [1, 0.75], "too_short", seconds=0.5) is None
    assert engine.embed.await_count == 3
    load.assert_awaited_once_with(engine.model_id)
