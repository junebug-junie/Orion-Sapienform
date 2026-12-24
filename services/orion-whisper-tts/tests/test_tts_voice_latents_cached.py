"""The reference clips are read once per voice, not once per sentence (2026-12-23).

Coqui's own path encodes every clip again for each sentence. On athena's P4 that
was over a second a sentence before any speech was made.
"""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
for p in (str(REPO_ROOT), str(SERVICE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.tts import _SENTENCE_PAUSE_SAMPLES, CoquiBackend  # noqa: E402


class _Model:
    def __init__(self) -> None:
        self.reads: list[dict] = []
        self.spoken: list[tuple] = []

    def get_conditioning_latents(self, **kw):
        self.reads.append(kw)
        return "latent", "embedding"

    def inference(self, text, language, latent, embedding, **kw):
        self.spoken.append((text, language, latent, embedding, kw))
        return {"wav": np.ones(100, dtype=np.float32)}


def _save_wav(*, wav, path):
    with wave.open(path, "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(24000)
        out.writeframes((wav * 1000).astype("<i2").tobytes())


@pytest.fixture
def backend(tmp_path):
    voice = tmp_path / "voice"
    voice.mkdir()
    for i in (1, 2):
        (voice / f"chunk_{i}.wav").write_bytes(b"RIFF")
    b = CoquiBackend.__new__(CoquiBackend)
    b._latents = {}
    b.cfg = SimpleNamespace(
        tts_backend="coqui", tts_model_name="xtts_v2", tts_default_language="en", tts_split_sentences=True,
        tts_default_speaker=None, tts_default_speaker_wav=str(voice), tts_voice_profile_dir=str(tmp_path), tts_use_gpu=True,
    )
    config = SimpleNamespace(
        temperature=0.75, length_penalty=1.0, repetition_penalty=5.0, top_k=50, top_p=0.85,
        gpt_cond_len=30, gpt_cond_chunk_len=4, max_ref_len=30, sound_norm_refs=False,
    )
    b.tts = SimpleNamespace(synthesizer=SimpleNamespace(
        tts_model=_Model(), tts_config=config, save_wav=_save_wav,
        split_into_sentences=lambda text: [s.strip() + "." for s in text.split(".") if s.strip()],
    ))
    b.voice_dir = voice
    return b


def _say(backend, text):
    return backend.synthesize(text, voice_id=None, language=None, options=None)


def test_clips_are_read_once_across_sentences_and_requests(backend):
    model = backend.tts.synthesizer.tts_model
    out = _say(backend, "One. Two. Three.")
    _say(backend, "Four.")
    assert [s[0] for s in model.spoken] == ["One.", "Two.", "Three.", "Four."]
    assert len(model.reads) == 1
    assert out.duration_sec == pytest.approx(3 * (100 + _SENTENCE_PAUSE_SAMPLES) / 24000)


def test_the_voice_keeps_the_checkpoints_own_settings(backend):
    """The library's defaults differ from the checkpoint's (repetition_penalty 10
    against 5, max_ref_length and gpt_cond_len too). Using them would change how Orion sounds."""
    model = backend.tts.synthesizer.tts_model
    _say(backend, "One.")
    read = dict(model.reads[0])
    assert [Path(p).name for p in read.pop("audio_path")] == ["chunk_1.wav", "chunk_2.wav"]
    assert read == {"gpt_cond_len": 30, "gpt_cond_chunk_len": 4, "max_ref_length": 30, "sound_norm_refs": False}
    assert model.spoken[0][1:4] == ("en", "latent", "embedding")
    assert model.spoken[0][4] == {
        "temperature": 0.75, "length_penalty": 1.0, "repetition_penalty": 5.0, "top_k": 50, "top_p": 0.85,
    }


def test_a_replaced_clip_is_read_again(backend):
    _say(backend, "One.")
    os.utime(backend.voice_dir / "chunk_1.wav", ns=(1, 1))
    _say(backend, "Two.")
    assert len(backend.tts.synthesizer.tts_model.reads) == 2
