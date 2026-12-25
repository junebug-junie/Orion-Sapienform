"""One car-mic clip as Juniper's chat turn (free roam spec 2026-12-25, operator op "talk").

The Hub panel's talk button asks the Pi to record the car mic for a few
seconds and send the clip to Hub over the same /ws path explore-talk uses
(app/talk_client.py). Hub runs the turn in her open browser thread and sends
Orion's spoken reply back on the socket; it plays on the car speaker.

Same switches and device checks as explore-talk: ORION_BODY_TALK_ENABLED,
ORION_BODY_HUB_WS_URL, and the measured mic and speaker cards. The mic is open
only for the seconds asked for.

What "sent" means: the clip went to Hub. It does not mean Hub ran a turn (Hub
refuses when no browser thread is open) and it does not mean anyone heard the
reply.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, Callable, Optional

from app.talk_client import HUB_WS_ENV, TalkClient, _aplay_b64

# After the clip is sent the socket stays open this long for Orion's spoken reply.
REPLY_LISTEN_S = 90.0
CONNECT_TIMEOUT_S = 10.0


def record_clip(seconds: float, *, spawn: Optional[Callable[[], Any]] = None,
                sleep: Callable[[float], None] = time.sleep) -> tuple[Optional[str], Optional[dict]]:
    """(base64 wav, capture meta) for one clip of the car mic. The clip is None when arecord gave no wav.
    Raises RuntimeError when the mic card is unset or is not a USB capture card (same check as explore-talk)."""
    from app import cli

    proc = (spawn or cli._spawn_arecord)()
    sleep(max(0.0, float(seconds)))
    return cli.finish_arecord(proc), cli._capture_meta()


async def send_clip(ws_url: str, lease_id: str, clip_b64: str, meta: Optional[dict], *,
                    on_sent: Callable[[], None], play_fn: Callable[[str], Any] = _aplay_b64,
                    listen_s: float = REPLY_LISTEN_S, connect: Optional[Callable[..., Any]] = None) -> None:
    """Connect as the car, send the clip, then play what Hub sends back until listen_s runs out."""
    if connect is None:
        import websockets

        connect = websockets.connect
    async with connect(ws_url, max_size=10_000_000) as ws:
        await ws.send(json.dumps({"type": "car_hello", "audio_origin": "car", "car_lease_id": lease_id}))
        msg: dict = {"audio": clip_b64, "audio_format": "wav", "audio_origin": "car", "car_lease_id": lease_id,
                     "disable_tts": False}
        if meta:
            msg["client_audio_meta"] = meta
        await ws.send(json.dumps(msg))
        on_sent()
        try:
            await asyncio.wait_for(TalkClient._pump_replies(ws, play_fn, asyncio.Event()), timeout=listen_s)
        except asyncio.TimeoutError:
            pass


def talk(seconds: float, lease_id: str, *, env: Optional[dict] = None, record: Callable[..., Any] = record_clip,
         send: Callable[..., Any] = send_clip, on_result: Optional[Callable[[dict], None]] = None) -> dict:
    """Record, send, listen. Returns {"sent": bool, "reason": word or None, ...}. Never raises.

    The result is returned (and given to on_result) as soon as the clip is sent or has failed; the
    socket then stays open for the spoken reply."""
    e = os.environ if env is None else env
    result: dict = {"sent": False, "reason": None, "talk_seconds": float(seconds)}
    done = {"told": False}

    def tell() -> None:
        if not done["told"]:
            done["told"] = True
            if on_result is not None:
                on_result(dict(result))

    try:
        clip, meta = record(seconds)
    except Exception as exc:  # noqa: BLE001 - a bad mic card is an answer, not a crash
        result.update(reason="mic_failed", error=f"{type(exc).__name__}: {exc}"[:300])
        tell()
        return result
    if not clip:
        result.update(reason="no_audio_captured")
        tell()
        return result
    if meta:
        result["capture_device"] = meta.get("capture_device")
    result["b64_chars"] = len(clip)

    def sent() -> None:
        result.update(sent=True, note="clip sent to Hub; Hub decides whether a turn runs")
        tell()

    try:
        asyncio.run(send(str(e.get(HUB_WS_ENV, "")), lease_id, clip, meta, on_sent=sent))
    except Exception as exc:  # noqa: BLE001
        if not result["sent"]:
            result.update(reason="hub_unreachable", error=f"{type(exc).__name__}: {exc}"[:300])
    tell()
    return result
