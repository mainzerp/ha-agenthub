"""Recovery from incomplete local recordings and interrupted speaker sample migrations."""

import asyncio
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from app.voice import recordings
from app.voice.reembed import RecordingReembedder, VoiceTurnRepository

_RATE = 16000
_PCM = b"\x04\x00" * 1600


@pytest.fixture
def local_recordings(monkeypatch, tmp_path):
    monkeypatch.setattr(recordings, "recordings_dir", lambda: tmp_path)
    return tmp_path


def _link(directory, index, audio):
    turn_id = f"{index:032x}"
    name = recordings.audio_file_name(turn_id)
    if audio is not None:
        (directory / name).write_bytes(audio)
    return {
        "id": turn_id,
        "sample_model": "before",
        "assigned_profile_id": 1,
        "assigned_sample_id": index,
        "audio_path": name,
    }


async def test_batch_continues_after_corrupt_files_and_rejects_bad_embeddings(local_recordings, monkeypatch):
    wav = recordings.encode_wav(_PCM, _RATE)
    rows = [
        _link(local_recordings, 1, None),
        _link(local_recordings, 2, b"invalid"),
        _link(local_recordings, 3, recordings.encode_wav(b"", _RATE)),
    ]
    rows[0]["audio_path"] = "invalid.wav"
    rows.extend(_link(local_recordings, i, wav) for i in range(4, 10))
    monkeypatch.setattr(VoiceTurnRepository, "list_sample_links", AsyncMock(return_value=rows))
    # A missing replacement means the row was reassigned during the batch.
    replace = AsyncMock(side_effect=[OSError, None, 42])
    monkeypatch.setattr(VoiceTurnRepository, "replace_linked_sample", replace)
    embed = AsyncMock(side_effect=[RuntimeError, [], [float("nan")], [0, 1], [0, 1], [1, 0]])
    centroids = Mock()
    job = RecordingReembedder(SimpleNamespace(model_id="after", embed=embed), centroids)
    result = await job.run(num_threads=2, trigger="manual")
    assert (result.failed, result.skipped, result.reembedded) == (7, 1, 1)
    assert embed.await_count == 6
    assert [c.kwargs["expected_sample_id"] for c in replace.await_args_list] == [7, 8, 9]
    assert replace.await_args.kwargs["embedding"] == np.array([1, 0], dtype=np.float32).tobytes()
    centroids.invalidate.assert_called_once()
    assert job.last_run == result and not job.running


async def test_cancellation_releases_migration_lock_without_publishing_a_result(local_recordings, monkeypatch):
    row = _link(local_recordings, 1, recordings.encode_wav(_PCM, _RATE))
    monkeypatch.setattr(VoiceTurnRepository, "list_sample_links", AsyncMock(return_value=[row]))
    embed = AsyncMock(side_effect=asyncio.CancelledError)
    centroids = Mock()
    job = RecordingReembedder(SimpleNamespace(model_id="after", embed=embed), centroids)
    with pytest.raises(asyncio.CancelledError):
        await job.run(num_threads=1, trigger="startup")
    assert job.status() == {"running": False, "last_run": None}
    centroids.invalidate.assert_not_called()


def test_stereo_recording_is_rejected_before_embedding(local_recordings):
    path = local_recordings / "stereo.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(_RATE)
        stream.writeframes(_PCM)
    with pytest.raises(ValueError, match="unsupported WAV"):
        recordings.read_wav_pcm(path)


async def test_unwritable_recording_directory_leaves_database_untouched(monkeypatch, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_bytes(b"existing")
    monkeypatch.setattr(recordings, "recordings_dir", lambda: blocked)
    insert = AsyncMock()
    monkeypatch.setattr(VoiceTurnRepository, "add_turn", insert)
    turn = recordings.TurnRecording(
        turn_id=recordings.new_turn_id(),
        pcm=_PCM,
        sample_rate=_RATE,
        vector=np.array([1, 0]),
        model_id="test",
        status="unknown",
    )
    assert not await recordings.store_recording(turn)
    insert.assert_not_awaited()
    assert blocked.read_bytes() == b"existing"


async def test_removal_continues_after_invalid_missing_and_locked_recordings(local_recordings):
    invalid = local_recordings / "other.wav"
    invalid.write_bytes(b"keep")
    locked = local_recordings / recordings.audio_file_name(recordings.new_turn_id())
    locked.mkdir()
    target = local_recordings / recordings.audio_file_name(recordings.new_turn_id())
    target.write_bytes(b"remove")
    removed = await recordings.delete_audio_files([invalid.name, locked.name, target.name, target.name])
    assert removed == 1 and not target.exists()
    assert locked.is_dir() and invalid.read_bytes() == b"keep"
