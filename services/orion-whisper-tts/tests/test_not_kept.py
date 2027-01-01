"""The transcript and the spoken reply of a turn that is not kept carry the mark of the request, so orion-bus-mirror records neither."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("whisper", MagicMock())
sys.modules.setdefault("torch", MagicMock())

from app import stt_worker, tts_worker  # noqa: E402
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from orion.core.bus.codec import OrionCodec  # noqa: E402
from orion.core.bus.not_kept import is_marked, keeping_nothing, marked  # noqa: E402


@pytest.mark.parametrize("not_kept", [False, True])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("worker, kind, payload", [
    (stt_worker, "stt.transcribe.request", {"audio_b64": "QQ=="}), (tts_worker, "tts.synthesize.request", {"text": "hi"})])
def test_the_answer_carries_the_mark_of_the_request(monkeypatch, worker, kind, payload, not_kept, fails):
    sent = []

    async def publish(_channel, envelope):
        sent.append(marked(envelope))    # as OrionBusAsync.publish does

    async def once(_bus, _channel, handle, **_k):
        with keeping_nothing(not_kept):
            data = OrionCodec().encode(marked(BaseEnvelope(kind=kind, source=ServiceRef(name="hub"), reply_to="orion:back", payload=payload)))
        out = handle({"data": data})
        if asyncio.iscoroutine(out):
            await out
        await asyncio.gather(*tts_worker._inflight)

    def work(*_a, **_k):
        if fails:
            raise RuntimeError("no voice")
        return SimpleNamespace(audio_b64="QQ==", content_type="audio/wav", duration_sec=1.0, metadata={}) if worker is tts_worker else ("hi", {})

    engine = SimpleNamespace(transcribe=work, synthesize_to_b64=work)
    monkeypatch.setattr(worker, "get_stt_engine" if worker is stt_worker else "get_tts_engine", lambda: engine)
    monkeypatch.setattr(worker, "run_subscription", once)
    monkeypatch.setattr(tts_worker, "_synth_slot", asyncio.Lock())
    listen = worker.stt_listener_worker if worker is stt_worker else worker.listener_worker
    asyncio.run(listen(SimpleNamespace(enabled=True, codec=OrionCodec(), publish=publish)))
    assert [is_marked(e.trace) for e in sent] == [not_kept]
