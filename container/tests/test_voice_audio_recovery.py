"""Voice detector and speaker model boundaries using synthetic, in-memory audio."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from app.voice import audio, speaker_engine, vad


class _Detector:
    """Emit the first window immediately and a final short segment on flush."""

    def __init__(self):
        self.windows = []
        self.pending = []

    def reset(self):
        self.windows.clear()
        self.pending.clear()

    def accept_waveform(self, samples):
        if not self.windows:
            self.pending.append(SimpleNamespace(start=0, samples=samples))
        self.windows.append(samples)

    def flush(self):
        self.pending.append(SimpleNamespace(start=sum(map(len, self.windows[:-1])), samples=self.windows[-1]))

    def empty(self):
        return not self.pending

    @property
    def front(self):
        return self.pending[0]

    def pop(self):
        self.pending.pop(0)


@pytest.mark.parametrize("configured_window", [0, 256])
async def test_detector_receives_every_sample_and_drains_final_segment(tmp_path, monkeypatch, configured_window):
    config = SimpleNamespace(silero_vad=SimpleNamespace(window_size=configured_window), validate=lambda: True)
    detector = _Detector()
    factory = Mock(return_value=detector)
    module = SimpleNamespace(VadModelConfig=lambda: config, VoiceActivityDetector=factory)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    monkeypatch.setattr(vad, "sherpa_available", lambda: True)
    path = tmp_path / "test.onnx"
    trimmer = vad.VoiceActivityTrimmer(model_path_resolver=AsyncMock(return_value=path))
    assert await trimmer.ensure_ready()
    assert trimmer.state == "ready"
    assert config.provider == "cpu" and config.num_threads == 1
    assert config.sample_rate == audio.SUPPORTED_SAMPLE_RATE
    assert config.silero_vad.model == str(path)
    assert config.silero_vad.max_speech_duration == audio.MAX_AUDIO_SECONDS
    factory.assert_called_once_with(config, buffer_size_in_seconds=audio.MAX_AUDIO_SECONDS + 5)

    window = configured_window or 512
    samples = np.arange(2 * window + 80, dtype="<i2")
    for pcm in (samples.tobytes(), samples[::-1].tobytes()):
        trimmed = await trimmer.trim(pcm, audio.SUPPORTED_SAMPLE_RATE)
        assert [len(frame) for frame in detector.windows] == [window, window, 80]
        np.testing.assert_array_equal(np.concatenate(detector.windows), audio.pcm_s16le_to_float32(pcm))
        assert trimmed.pcm == pcm
        assert trimmed.vad and trimmed.speech_s == round((window + 80) / audio.SUPPORTED_SAMPLE_RATE, 3)
        assert not detector.pending


def test_missing_sherpa_is_reported_by_both_model_loaders(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    assert not vad.sherpa_available()
    with pytest.raises(vad.VadUnavailableError, match="not installed"):
        vad._sherpa_vad_factory(tmp_path)
    with pytest.raises(speaker_engine.SpeakerEngineUnavailableError, match="not installed"):
        speaker_engine._sherpa_extractor_factory(tmp_path, 1)


def test_invalid_model_configs_fail_before_building_native_detectors(tmp_path, monkeypatch):
    config = SimpleNamespace(silero_vad=SimpleNamespace(), validate=lambda: False)
    module = SimpleNamespace(VadModelConfig=lambda: config, SpeakerEmbeddingExtractorConfig=Mock(return_value=config))
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    with pytest.raises(vad.VadUnavailableError, match="Invalid VAD"):
        vad._sherpa_vad_factory(tmp_path)
    with pytest.raises(speaker_engine.SpeakerEngineUnavailableError, match="Invalid speaker"):
        speaker_engine._sherpa_extractor_factory(tmp_path, 1)


@pytest.mark.parametrize("model", ["vad", "speaker"])
async def test_concurrent_model_warmups_load_once(model, tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def resolve():
        started.set()
        await release.wait()
        return tmp_path / "local.onnx"

    factory = Mock(return_value=Mock())
    if model == "vad":
        loader = vad.VoiceActivityTrimmer(model_path_resolver=resolve, detector_factory=factory)
    else:
        loader = speaker_engine.SpeakerEngine(model_path_resolver=resolve, extractor_factory=factory)
    first = asyncio.create_task(loader.ensure_ready())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert loader.status == "loading"
    if model == "vad":
        assert loader.state == "pending"
    second = asyncio.create_task(loader.ensure_ready())
    await asyncio.sleep(0)
    release.set()
    assert await asyncio.gather(first, second) == [True, True]
    assert await loader.ensure_ready()
    assert loader.status == "ready"
    factory.assert_called_once()


async def test_cancelled_detector_start_can_retry_and_cancelled_detection_propagates(tmp_path):
    resolver = AsyncMock(side_effect=[asyncio.CancelledError, tmp_path / "detector"])
    trimmer = vad.VoiceActivityTrimmer(
        model_path_resolver=resolver, detector_factory=lambda path: Mock(side_effect=asyncio.CancelledError)
    )
    with pytest.raises(asyncio.CancelledError):
        await trimmer.ensure_ready()
    assert trimmer.state == "pending" and trimmer.last_error is None
    assert await trimmer.ensure_ready()
    with pytest.raises(asyncio.CancelledError):
        await trimmer.trim(b"\x01\x00" * 1024, audio.SUPPORTED_SAMPLE_RATE)


def test_failed_removal_of_locked_detector_copy_is_nonfatal(monkeypatch, tmp_path):
    monkeypatch.setattr(vad.voice_model, "data_model_dir", lambda: tmp_path)
    model = Mock()
    model.resolve.return_value = tmp_path.resolve() / vad.voice_model.VAD_MODEL_FILENAME
    model.is_file.return_value = True
    model.unlink.side_effect = PermissionError
    vad._discard_data_copy(model)
    model.unlink.assert_called_once()


def test_oversized_and_incomplete_wave_headers_are_bounded():
    header = b"RIFF" + bytes(4) + b"WAVE"
    assert audio.find_wav_data_offset(header + b"JUNK" + (99999).to_bytes(4, "little")) == 44
    buffer = audio.PcmBuffer(max_bytes=4)
    buffer.append(header)
    buffer.append(b"")
    assert buffer.finish() == b""
    buffer.append(b"\x01\x00" * 2)
    buffer.append(b"\x02\x00")
    assert buffer.truncated and buffer.finish() == b"\x01\x00" * 2
