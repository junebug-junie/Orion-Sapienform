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

After that this listens until the answer has played, however long the turn takes.
Hub answers a car turn only on the socket the clip came on: when that socket
closes, the turn still ends and its text is in her Hub thread, but the spoken
answer is lost here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any, Callable, Optional

from app.talk_client import HUB_WS_ENV, _aplay_b64, mic_open, pump_replies, speech_ended

logger = logging.getLogger("orion-body.talk_once")

LOOK_EVERY_S = 0.25
# Hub says "turn_closed" and "a voice is coming" on two paths, so they can cross. This is only that gap.
SPEECH_NEWS_S = 10.0


def record_clip(seconds: float, *, spawn: Optional[Callable[[], Any]] = None,
                sleep: Callable[[float], None] = time.sleep) -> tuple[Optional[str], Optional[dict], Optional[float]]:
    """(base64 wav, capture meta, time.monotonic() at the recording's end) for one clip of the car mic. The clip is None
    when arecord gave no wav.
    Raises RuntimeError when the mic card is unset or is not a USB capture card (same check as explore-talk)."""
    from app import cli

    mic_open.open_quietly()
    try:
        proc = (spawn or cli._spawn_arecord)()
        sleep(max(0.0, float(seconds)))
        clip = cli.finish_arecord(proc)
    finally:
        mic_open.clear()
    return clip, cli._capture_meta(), cli.LAST_CAPTURE_ENDED


class _Answer:
    """What Hub has said about one clip, and why there is nothing more to listen for."""

    def __init__(self, turn_id: str) -> None:
        self.turn_id = turn_id
        self.longest_turn_sec: Optional[float] = None    # Hub's own limit; None from a Hub that does not say it
        self.closed_at: Optional[float] = None
        self._corr: Any = None
        self._stopped = False
        self._refused = False
        self._begun = False
        self._other_answers = 0
        self._voice: dict = {}    # correlation_id -> what is known of that reply's sound

    def _of(self, corr: Any) -> dict:
        return self._voice.setdefault(corr, {"coming": False, "made": False, "got": 0, "played": 0, "failed": 0, "last": False})

    def on_frame(self, msg: dict) -> None:
        kind = msg.get("kind")
        limit = msg.get("longest_turn_sec")
        if msg.get("type") == "connection_ready" and isinstance(limit, (int, float)) and limit > 0:
            self.longest_turn_sec = float(limit)
        if kind == "turn_closed" and msg.get("client_turn_id") == self.turn_id:
            self.closed_at = time.monotonic()
            self._corr = msg.get("correlation_id")
            self._stopped = bool(msg.get("stopped"))
        elif kind in ("tts_pending", "tts_finished"):
            self._of(msg.get("correlation_id"))["coming" if kind == "tts_pending" else "made"] = True
        elif msg.get("audio_response"):
            self._of(msg.get("correlation_id"))["got"] += 1    # a continuer has an id of its own: never part of the answer
        elif msg.get("client_turn_id") == self.turn_id:
            self._begun = True    # her words, or the start of the turn
        elif kind == "turn_closed" and not msg.get("client_turn_id"):
            self._other_answers += 1    # the hello is a message too
        elif msg.get("error"):
            self._other_answers += 1
            self._refused = True

    def on_played(self, msg: dict, ok: bool) -> None:
        voice = self._of(msg.get("correlation_id"))
        voice["played"] += 1
        voice["failed"] += 0 if ok else 1
        voice["last"] |= msg.get("chunk_total") is not None and msg.get("chunk_index") == msg["chunk_total"] - 1

    def over(self) -> Optional[str]:
        if self.closed_at is None:
            # Hub answers the hello and the clip once each. A clip it refuses gets an error and never a turn_closed.
            return "hub_refused" if not self._begun and self._other_answers >= 2 and self._refused else None
        voice = self._of(self._corr)
        if voice["last"] or (voice["made"] and voice["played"] == voice["got"]):
            if voice["failed"]:
                return "speaker_failed"
            return "answer_played" if voice["last"] else "answer_cut_short"
        if not voice["coming"] and not voice["got"] and (
                self._stopped or not self._corr or time.monotonic() - self.closed_at > SPEECH_NEWS_S):
            return "no_spoken_answer"
        return None


async def send_clip(ws_url: str, lease_id: str, clip_b64: str, meta: Optional[dict], *, ended_at: Optional[float] = None,
                    on_sent: Callable[[], None], play_fn: Callable[[str], Any] = _aplay_b64,
                    lease_live: Callable[[], bool] = lambda: True, connect: Optional[Callable[..., Any]] = None) -> str:
    """Connect as the car, send the clip, then play what Hub sends back until the answer is over. Returns why it stopped
    listening."""
    if connect is None:
        import websockets

        connect = websockets.connect
    answer = _Answer(f"car-{uuid.uuid4().hex}")
    # websockets pings Hub and answers Hub's pings by itself while the turn runs: playing is on another thread.
    async with connect(ws_url, max_size=10_000_000) as ws:
        await ws.send(json.dumps({"type": "car_hello", "audio_origin": "car", "car_lease_id": lease_id}))
        msg: dict = {"audio": clip_b64, "audio_format": "wav", "audio_origin": "car", "car_lease_id": lease_id,
                     "client_turn_id": answer.turn_id, "disable_tts": False}
        if meta:
            msg["client_audio_meta"] = meta
        msg.update(speech_ended(ended_at))
        await ws.send(json.dumps(msg))
        on_sent()
        sent_at = time.monotonic()
        pump = asyncio.create_task(pump_replies(
            ws, play_fn, asyncio.Event(), on_frame=answer.on_frame, on_played=answer.on_played))
        try:
            while True:
                await asyncio.wait({pump}, timeout=LOOK_EVERY_S)
                ended = answer.over()
                if ended:
                    return ended
                if pump.done():
                    return "socket_closed"
                if not lease_live():
                    return "lease_ended"
                limit = answer.longest_turn_sec
                if limit is not None and answer.closed_at is None and time.monotonic() - sent_at > limit:
                    return "no_answer_in_time"
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)


def talk(seconds: float, lease_id: str, *, env: Optional[dict] = None, record: Callable[..., Any] = record_clip,
         send: Callable[..., Any] = send_clip, on_result: Optional[Callable[[dict], None]] = None,
         lease_live: Callable[[], bool] = lambda: True) -> dict:
    """Record, send, listen. Returns {"sent": bool, "reason": word or None, ...}. Never raises.

    on_result gets the result as soon as the clip is sent or has failed. The call itself returns when the
    answer is over, with why under "listen_ended"."""
    e = os.environ if env is None else env
    result: dict = {"sent": False, "reason": None, "talk_seconds": float(seconds)}
    done = {"told": False}

    def tell() -> None:
        if not done["told"]:
            done["told"] = True
            if on_result is not None:
                try:
                    on_result(dict(result))
                except Exception:  # noqa: BLE001 - the clip is out: her answer still has to be heard
                    logger.exception("talk_once_result_not_told")

    try:
        clip, meta, ended_at = record(seconds)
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
        result["listen_ended"] = asyncio.run(
            send(str(e.get(HUB_WS_ENV, "")), lease_id, clip, meta, ended_at=ended_at, on_sent=sent,
                 lease_live=lease_live))
    except Exception as exc:  # noqa: BLE001
        if result["sent"]:
            result["listen_ended"] = f"{type(exc).__name__}: {exc}"[:300]
        else:
            result.update(reason="hub_unreachable", error=f"{type(exc).__name__}: {exc}"[:300])
    tell()
    return result
