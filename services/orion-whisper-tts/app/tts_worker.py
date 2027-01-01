# services/orion-whisper-tts/app/tts_worker.py

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional, cast

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.not_kept import handling
from orion.core.bus.resilience import run_subscription
from orion.schemas.tts import TTSRequestPayload, TTSResultPayload

from .settings import settings
from .tts import TTSOutput, TTSEngine

logger = logging.getLogger("orion-whisper-tts.worker")

_tts_engine: TTSEngine | None = None
_tts_engine_lock = threading.Lock()

# One clip at a time. XTTS keeps the running clip's state on the model object
# (its GPT cache), so two at once would mix, and the small card is no faster for it.
_tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-synth")

# Held from the start of a clip until its thread is really done, also after a timeout.
_synth_slot = asyncio.Lock()


async def _synthesize_in_turn(fn: Callable[[], TTSOutput], timeout: float | None) -> TTSOutput:
    """Run one clip when the one before it is done. `timeout` covers this clip alone.

    Two open pages can each ask for a clip. With the wait counted in, a slow
    clip in front would time out the one behind it and cut that reply short.
    The wait has a limit of its own, of the same length.
    """
    await asyncio.wait_for(_synth_slot.acquire(), timeout)

    try:
        future = asyncio.get_running_loop().run_in_executor(_tts_executor, fn)
    except BaseException:
        _synth_slot.release()
        raise
    future.add_done_callback(lambda _: _synth_slot.release())
    # shield: a timeout cannot stop the thread, so the slot must stay taken until it ends.
    return await asyncio.wait_for(asyncio.shield(future), timeout)


# Running synthesis tasks. asyncio keeps only a weak reference to a task, so an
# unreferenced fire-and-forget task can be garbage-collected mid-run.
_inflight: set[asyncio.Task] = set()


def get_tts_engine() -> TTSEngine:
    global _tts_engine
    with _tts_engine_lock:
        if _tts_engine is None:
            _tts_engine = TTSEngine()
        return _tts_engine


async def warm_tts() -> None:
    """Load the voice at boot and make one unheard clip.

    The model used to load on the first request. On 2026-12-23 that was 100 of
    the seconds Juniper waited for one reply. The clip also warms the GPU
    kernels and reads the reference clips. A failure is logged, never fatal:
    the next request tries the load again, as it always did.
    """
    try:
        out = await _synthesize_in_turn(
            lambda: get_tts_engine().synthesize_to_b64("Hello there."), timeout=None
        )
        logger.info("tts_warm_done synthesis_ms=%s", out.metadata.get("synthesis_ms"))
    except Exception as exc:
        logger.error("tts_warm_failed error=%s", exc, exc_info=True)


async def process_tts_request(
    bus: OrionBusAsync,
    envelope: BaseEnvelope,
    raw_payload: Dict[str, Any],
) -> None:
    """
    Handles a single TTS request from the bus.
    Supports both legacy dict payloads and Typed Envelopes.
    """
    # 1. Extract request data (Hybrid Access Pattern)
    request_data: Optional[TTSRequestPayload] = None
    reply_to = envelope.reply_to
    is_legacy = False
    legacy_trace_id: Optional[str] = None

    # Try to parse as typed request
    if envelope.kind == "tts.synthesize.request":
        try:
            request_data = TTSRequestPayload.model_validate(envelope.payload)
        except Exception as e:
            logger.warning(
                "[%s] Invalid typed payload for %s: %s",
                envelope.correlation_id,
                envelope.kind,
                e,
            )

    # Check for legacy request
    elif envelope.kind == "legacy.message":
        is_legacy = True

    # Fallback/Legacy payload inspection
    if request_data is None:
        # Legacy payload: {"text": "...", "response_channel": "..."}
        # Note: If it was wrapped by Codec, envelope.payload IS the legacy dict.
        text = None
        if envelope.payload:
            text = envelope.payload.get("text")

        # Also check raw_payload just in case Codec behaved differently
        if not text and raw_payload:
            text = raw_payload.get("text")

        if text:
            # Map legacy fields to model
            # We assume it is legacy if we fell back to this parsing
            is_legacy = True

            payload_src = envelope.payload if envelope.payload else raw_payload

            voice_id = payload_src.get("voice_id")
            language = payload_src.get("language")
            legacy_trace_id = payload_src.get("trace_id")

            request_data = TTSRequestPayload(
                text=text,
                voice_id=voice_id,
                language=language,
                options=payload_src.get("options"),
            )

            # Legacy reply channel handling if envelope.reply_to is missing
            if not reply_to:
                reply_to = payload_src.get("response_channel")

    if not request_data:
        logger.warning("[%s] Could not parse TTS request from payload.", envelope.correlation_id)
        return

    if not reply_to:
        logger.warning("[%s] No reply_to/response_channel specified. Dropping.", envelope.correlation_id)
        return

    option_keys = (
        sorted(request_data.options.keys())
        if isinstance(request_data.options, dict)
        else []
    )
    logger.info(
        "[%s] Processing TTS request -> %s text_len=%d voice_id=%s language=%s "
        "options_keys=%s legacy=%s",
        envelope.correlation_id,
        reply_to,
        len(request_data.text),
        request_data.voice_id,
        request_data.language,
        option_keys,
        is_legacy,
    )

    # 2. Synthesize (run in thread pool)
    try:
        def _synthesize():
            engine = get_tts_engine()
            return engine.synthesize_to_b64(
                request_data.text,
                voice_id=request_data.voice_id,
                language=request_data.language,
                options=request_data.options,
            )

        result: TTSOutput = await _synthesize_in_turn(
            _synthesize,
            timeout=float(settings.whisper_tts_synth_timeout_sec),
        )
        audio_b64 = result.audio_b64
        metadata = result.metadata or {}

        # 3. Reply
        if is_legacy:
            # Legacy Reply: Raw Dict
            # Hub expects: {"audio_b64": "...", "trace_id": "..."}
            # Use original trace_id if available, else correlation_id
            final_trace_id = legacy_trace_id or str(envelope.correlation_id)

            legacy_reply = {
                "trace_id": final_trace_id,
                "audio_b64": audio_b64,
                "mime_type": result.content_type or "audio/wav",
                "metadata": metadata,
            }
            # Publish as dict -> JSON on wire
            await bus.publish(reply_to, legacy_reply)

        else:
            # Typed Reply: Envelope
            result_payload = TTSResultPayload(
                audio_b64=audio_b64,
                content_type=result.content_type,
                duration_sec=result.duration_sec,
                metadata=metadata,
            )

            response_envelope = envelope.derive_child(
                kind="tts.synthesize.result",
                source=ServiceRef(
                    name=settings.service_name,
                    version=settings.service_version,
                ),
                payload=result_payload,
                reply_to=None, # End of RPC chain
            )

            await bus.publish(reply_to, response_envelope)

        logger.info(
            "[%s] Sent TTS reply to %s audio_b64_len=%d content_type=%s "
            "duration_sec=%s metadata=%s",
            envelope.correlation_id,
            reply_to,
            len(audio_b64),
            result.content_type,
            result.duration_sec,
            metadata,
        )

    except Exception as e:
        logger.error(
            "[%s] FAILED to synthesize TTS: %s",
            envelope.correlation_id,
            e,
            exc_info=True,
        )
        # Publish error if possible
        try:
            if is_legacy:
                err_payload: dict[str, Any] = {"error": str(e), "ok": False}
                if legacy_trace_id:
                    err_payload["trace_id"] = legacy_trace_id
                elif request_data and envelope:
                    err_payload["trace_id"] = str(envelope.correlation_id)
                await bus.publish(reply_to, err_payload)
            else:
                error_envelope = envelope.derive_child(
                    kind="system.error",
                    source=ServiceRef(
                        name=settings.service_name,
                        version=settings.service_version,
                    ),
                    payload={
                        "error": "tts_synthesis_failed",
                        "details": str(e)
                    },
                )
                await bus.publish(reply_to, error_envelope)
        except Exception:
            pass


async def listener_worker(bus: OrionBusAsync, *, stop: asyncio.Event | None = None) -> None:
    """
    Subscribes to CHANNEL_TTS_INTAKE and processes messages.
    """
    if not bus.enabled:
        logger.error("Bus is disabled. Whisper/TTS listener exiting.")
        return

    logger.info(
        "👂 Subscribing to TTS intake: %s",
        settings.channel_tts_intake,
    )

    def _handle(msg: dict) -> None:
        try:
            # Decode using Codec
            data = msg.get("data")
            decoded = bus.codec.decode(data)

            if not decoded.ok:
                logger.warning(
                    "Decode failed on %s: %s",
                    settings.channel_tts_intake,
                    decoded.error
                )
                return

            # Process asynchronously (fire and forget task to not block listener).
            # Returns None, not the task: run_subscription awaits a returned awaitable.
            with handling(decoded.envelope):    # the task takes it along
                task = asyncio.create_task(
                    process_tts_request(bus, decoded.envelope, decoded.raw)
                )
            _inflight.add(task)
            task.add_done_callback(_inflight.discard)

        except Exception:
            logger.error("Error processing message loop", exc_info=True)

    await run_subscription(
        bus, settings.channel_tts_intake, _handle, stop_event=stop, name="whisper-tts-intake"
    )
