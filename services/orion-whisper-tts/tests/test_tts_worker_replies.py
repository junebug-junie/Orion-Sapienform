from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
for p in (str(REPO_ROOT), str(SERVICE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.tts import TTSOutput  # noqa: E402


@pytest.mark.asyncio
async def test_typed_reply_includes_metadata() -> None:
    from app.tts_worker import process_tts_request
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.schemas.tts import TTSRequestPayload

    bus = AsyncMock()
    envelope = BaseEnvelope(
        kind="tts.synthesize.request",
        source=ServiceRef(name="hub", version="0.1.0"),
        # BaseEnvelope.correlation_id is a strict UUID -- the old "cid-1"
        # placeholder stopped validating when the schema tightened.
        correlation_id="11111111-1111-4111-8111-111111111111",
        reply_to="orion:tts:result:test",
        payload=TTSRequestPayload(
            text="hi",
            voice_id="Ana Florence",
            language="en",
        ).model_dump(),
    )
    fake = TTSOutput(
        audio_b64="YWJj",
        metadata={"backend": "coqui", "model_name": "xtts", "language": "en"},
        duration_sec=1.0,
    )

    with patch("app.tts_worker.get_tts_engine") as get_engine:
        get_engine.return_value.synthesize_to_b64.return_value = fake
        with patch("app.tts_worker.settings") as st:
            st.whisper_tts_synth_timeout_sec = 30.0
            st.service_name = "whisper-tts"
            st.service_version = "0.1.0"
            await process_tts_request(bus, envelope, {})

    bus.publish.assert_awaited_once()
    published = bus.publish.await_args[0][1]
    assert published.payload["audio_b64"] == "YWJj"
    assert published.payload["metadata"]["backend"] == "coqui"


@pytest.mark.asyncio
async def test_legacy_reply_includes_metadata_and_mime_type() -> None:
    from app.tts_worker import process_tts_request
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    bus = AsyncMock()
    envelope = BaseEnvelope(
        kind="legacy.message",
        source=ServiceRef(name="hub", version="0.1.0"),
        correlation_id="22222222-2222-4222-8222-222222222222",
        reply_to=None,
        payload={
            "text": "hi",
            "response_channel": "orion:tts:result:legacy-1",
            "trace_id": "legacy-1",
        },
    )
    fake = TTSOutput(
        audio_b64="YWJj",
        content_type="audio/wav",
        metadata={"backend": "coqui", "model_name": "xtts"},
    )

    with patch("app.tts_worker.get_tts_engine") as get_engine:
        get_engine.return_value.synthesize_to_b64.return_value = fake
        with patch("app.tts_worker.settings") as st:
            st.whisper_tts_synth_timeout_sec = 30.0
            st.service_name = "whisper-tts"
            st.service_version = "0.1.0"
            await process_tts_request(bus, envelope, {})

    bus.publish.assert_awaited_once()
    channel, payload = bus.publish.await_args[0]
    assert channel == "orion:tts:result:legacy-1"
    assert payload["mime_type"] == "audio/wav"
    assert payload["metadata"]["backend"] == "coqui"
    assert payload["trace_id"] == "legacy-1"


@pytest.mark.asyncio
async def test_waiting_behind_another_clip_does_not_use_up_the_time_limit(monkeypatch) -> None:
    """Two open pages each ask for a clip. Together they take longer than the limit; each alone does not."""
    from app import tts_worker

    monkeypatch.setattr(tts_worker, "_synth_slot", asyncio.Lock())

    def clip(name: str):
        def _run():
            time.sleep(0.3)
            return name

        return _run

    done = await asyncio.gather(*(tts_worker._synthesize_in_turn(clip(n), timeout=0.45) for n in "ab"))
    assert done == ["a", "b"]


@pytest.mark.asyncio
async def test_a_clip_past_its_limit_keeps_its_place_until_it_is_really_done(monkeypatch) -> None:
    """A timeout cannot stop the thread, so the next clip must not start its clock yet."""
    from app import tts_worker

    monkeypatch.setattr(tts_worker, "_synth_slot", asyncio.Lock())
    with pytest.raises(asyncio.TimeoutError):
        await tts_worker._synthesize_in_turn(lambda: time.sleep(0.5), timeout=0.2)
    assert tts_worker._synth_slot.locked()
    assert await tts_worker._synthesize_in_turn(lambda: "next", timeout=0.45) == "next"
    assert not tts_worker._synth_slot.locked()


@pytest.mark.asyncio
async def test_a_failed_clip_frees_its_place(monkeypatch) -> None:
    from app import tts_worker

    monkeypatch.setattr(tts_worker, "_synth_slot", asyncio.Lock())

    def _broken():
        raise RuntimeError("no voice")

    with pytest.raises(RuntimeError, match="no voice"):
        await tts_worker._synthesize_in_turn(_broken, timeout=1)
    assert await tts_worker._synthesize_in_turn(lambda: "next", timeout=1) == "next"
