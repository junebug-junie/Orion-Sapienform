"""The Pi's Hub /ws client for explore-talk (spec docs/superpowers/specs/
2026-12-11-body-car-explore-talk-spec.md; PR #5022 design).

The Pi is a CLIENT of the existing Hub /ws path -- no second conversation
stack, no wake word. Hold-to-talk sends the same ``audio`` message the browser
sends. The Pi does NOT publish to orion:stt:intake or orion:tts:intake; Hub's
own websocket transcribe path runs the turn, and the reply comes back on this
socket as an ``audio_response`` frame, which plays on the speaker here.

``session_id`` is Juniper's open browser thread -- never the car lease id,
never "unknown". Hub resolves it server-side at the car claim gate; the Pi
sends no session_id at all and learns from an error frame when there is no
browser thread (fail closed: no turn, no speech). The lease id rides as a
separate ``car_lease_id`` field.

Switch discipline mirrors Hub: nothing here runs unless
ORION_BODY_TALK_ENABLED is true AND the session is live. Off, the mic never
records and the speaker stays quiet even with a speaker fitted (acceptance
check 1). Playback is UNVERIFIED until one attended session proves sound came
out (issue #5031 measured the device; hearing it has not happened); this
module never claims sound played -- it reports what it SENT.

Stdlib asyncio + the ``websockets`` package only: pydantic and redis are the
only runtime deps this service had, and this client needs no bus access --
the whole point is that it does not touch the bus speech channels.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import subprocess
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("orion-body.talk_client")

# The one switch on this side. Default off, matching Hub's
# HUB_EXPLORE_TALK_ENABLED=false; both must be on for anything to happen.
TALK_ENV = "ORION_BODY_TALK_ENABLED"
HUB_WS_ENV = "ORION_BODY_HUB_WS_URL"
# Hold-to-talk: the mic records ONLY while she holds the button. The room is
# never recorded between turns (spec privacy line). A safety cap on one clip.
CLIP_MAX_SEC = 30
ALSA_CARD_ENV = "ORION_BODY_AUDIO_CARD"   # measured card 4 = the Jieli speaker
ALSA_MIC_ENV = "ORION_BODY_AUDIO_MIC"     # capture device for arecord


def talk_enabled(env: Optional[dict] = None) -> bool:
    e = env if env is not None else os.environ
    return str(e.get(TALK_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


class TalkClient:
    """One /ws connection as the car. Reconnects with backoff.

    ``capture_fn`` returns base64 wav bytes for one held clip (None = nothing
    captured); injected so tests never touch ALSA and so the Pi's real capture
    (arecord while the button is held) stays one small function.
    ``play_fn`` takes base64 wav bytes; it runs aplay on the Pi. Neither ever
    claims to have been HEARD -- playback success here means "the bytes went
    to the speaker device" only.
    """

    def __init__(
        self,
        *,
        ws_url: Optional[str] = None,
        lease_id_provider: Callable[[], Optional[str]],
        capture_fn: Callable[[], Optional[str]],
        play_fn: Optional[Callable[[str], None]] = None,
        capture_meta_fn: Optional[Callable[[], Optional[dict]]] = None,
        env: Optional[dict] = None,
    ) -> None:
        e = env if env is not None else os.environ
        self._ws_url = ws_url or e.get(HUB_WS_ENV, "")
        self._lease_id_provider = lease_id_provider
        self._capture_fn = capture_fn
        self._play_fn = play_fn or _aplay_b64
        # Review round 3 (Q4): the card that CAPTURED a clip must reach Hub
        # durably, not just this process's stderr. The resolved device string
        # from _spawn_arecord rides the clip upload as client_audio_meta, and
        # Hub writes it as a capture_device_reported tick row.
        self._capture_meta_fn = capture_meta_fn

    async def run_forever(self, stop: asyncio.Event) -> None:
        """Reconnect loop. Exits when ``stop`` is set (session ended / switch
        off). A dropped socket ends the Hub-side quiet too -- that is Hub's
        rule, this side just reconnects."""
        backoff = 1.0
        while not stop.is_set():
            if not talk_enabled() or not self._ws_url:
                await _sleep_or_stop(stop, 5.0)
                continue
            try:
                await self._run_once(stop)
                backoff = 1.0
            except Exception as exc:  # noqa: BLE001 -- reconnect, never crash the runtime
                logger.warning("talk_client_ws_error err=%s", exc)
                await _sleep_or_stop(stop, min(backoff, 30.0))
                backoff = min(backoff * 2.0, 30.0)

    async def _run_once(self, stop: asyncio.Event) -> None:
        import websockets

        async with websockets.connect(self._ws_url, max_size=10_000_000) as ws:
            logger.info("talk_client_connected url=%s", self._ws_url)
            send_lock = asyncio.Lock()
            # The claim itself: audio_origin=car + the lease id as a separate
            # field. NO session_id here -- Hub fills her open browser thread,
            # and refuses the turn if there is none.
            await ws.send(json.dumps({
                "type": "car_hello",
                "audio_origin": "car",
                "car_lease_id": self._lease_id_provider() or "",
            }))
            recv_task = asyncio.create_task(self._pump_replies(ws, self._play_fn, stop))
            try:
                while not stop.is_set():
                    clip = await asyncio.to_thread(self._capture_fn)
                    if clip is None:
                        await _sleep_or_stop(stop, 0.5)
                        continue
                    msg: dict = {
                        "audio": clip,
                        "audio_format": "wav",
                        "audio_origin": "car",
                        "car_lease_id": self._lease_id_provider() or "",
                        "disable_tts": False,
                    }
                    if self._capture_meta_fn is not None:
                        try:
                            meta = self._capture_meta_fn()
                        except Exception:  # noqa: BLE001 -- a stamp must not eat the clip
                            meta = None
                        if meta:
                            msg["client_audio_meta"] = meta
                    async with send_lock:
                        await ws.send(json.dumps(msg))
                    logger.info("talk_client_clip_sent b64_chars=%d", len(clip))
            finally:
                recv_task.cancel()

    @staticmethod
    async def _pump_replies(ws: Any, play_fn: Callable[[str], None], stop: asyncio.Event) -> None:
        """Read the socket and play what Hub sends, one clip at a time and in order. Reading goes on while a clip
        plays, so a continuer (Hub's short "Heard you.") can be dropped when something newer is already here."""
        clips: asyncio.Queue = asyncio.Queue()
        player = asyncio.create_task(TalkClient._play_clips(ws, play_fn, clips))
        try:
            while not stop.is_set():
                raw = await ws.recv()
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if msg.get("audio_response"):
                    clips.put_nowait((msg, time.monotonic()))
                    await asyncio.sleep(0)  # the player gets its turn, however fast frames come
                elif msg.get("error"):
                    logger.info("talk_client_hub_error error=%r", msg.get("error"))
        except asyncio.CancelledError:
            player.cancel()
            raise
        except Exception as exc:  # noqa: BLE001 -- the outer loop reconnects
            logger.warning("talk_client_recv_error err=%s", exc)
        clips.put_nowait(None)  # what has arrived is still played
        try:
            await player
        except asyncio.CancelledError:
            player.cancel()
            raise

    @staticmethod
    async def _play_clips(ws: Any, play_fn: Callable[[str], None], clips: asyncio.Queue) -> None:
        while True:
            item = await clips.get()
            if item is None:
                return
            msg, arrived = item
            report: dict = {"type": "playback_done", "audio_origin": "car", "ok": False}
            corr = msg.get("correlation_id")
            if corr:
                report["correlation_id"] = corr
            # Echo the chunk position Hub put on the frame, so Hub can
            # tell which part of a multi-chunk reply this covers and
            # write one verdict row per line instead of one per chunk.
            for _k in ("chunk_index", "chunk_total"):
                if isinstance(msg.get(_k), int):
                    report[_k] = msg[_k]
            skip = _continuer_skip_reason(msg, waited=time.monotonic() - arrived, newer_clip=not clips.empty())
            if skip:
                report["reason"] = skip
                logger.info("talk_client_continuer_skipped reason=%s", skip)
            else:
                # Play, then tell Hub whether aplay accepted the bytes.
                # Hub starts the quiet on that report, not on its own send.
                # Accepted is still not proof she heard it.
                try:
                    played_on = await asyncio.to_thread(play_fn, msg["audio_response"])
                    report["ok"] = True
                    # Stamp which ALSA device accepted the bytes: card numbers
                    # move on replug, so Hub's playback_line_complete row can
                    # be read against the card that was actually used.
                    if isinstance(played_on, str) and played_on:
                        report["device"] = played_on
                    logger.info(
                        "talk_client_playback_submitted b64_chars=%d device=%s",
                        len(msg["audio_response"]), report.get("device") or "?",
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("talk_client_playback_failed err=%s", exc)
            try:
                await ws.send(json.dumps(report))
            except Exception as exc:  # noqa: BLE001
                logger.warning("talk_client_playback_report_failed err=%s", exc)


# Set while arecord runs (app.cli._capture_loop). A continuer must not sound into her next clip.
mic_open = threading.Event()


def _continuer_skip_reason(msg: dict, *, waited: float, newer_clip: bool) -> Optional[str]:
    """Why a continuer must stay silent now, or None. A clip of a reply is always played."""
    if msg.get("kind") != "continuer":
        return None
    if mic_open.is_set():
        return "mic_open"
    if newer_clip:
        return "newer_clip"
    limit = msg.get("play_within_sec")
    if isinstance(limit, (int, float)) and not isinstance(limit, bool) and waited > limit:
        return "late"
    return None


def _resolve_play_card(card: str, env: dict) -> str:
    """Check the configured card number against the host's USB playback cards.

    Card numbers are enumeration order, not identity: a ride and a USB replug
    can move them (docs/hardware/orion-body-wiring.md). The same /host/proc/
    asound/card*/stream0 read senses.py uses for the audio leaf is the check —
    only USB-Audio cards have stream0, and playback cards carry a "Playback:"
    section there. A number that no longer names a USB playback card raises:
    playing to ALSA's default (the Pi jack or HDMI) and exiting 0 would write
    playback_line_complete for sound nobody could hear.

    Returns "cardN (name)" for the report. An unreadable root is not a pass:
    without the check the number means nothing, so it raises too.
    """
    from app.senses import _usb_stream_cards  # same package; no new deps
    from pathlib import Path

    root = Path(env.get("ORION_BODY_PROC_ASOUND", "/host/proc/asound"))
    if not root.is_dir():
        raise RuntimeError(f"cannot verify playback card {card}: {root} unreadable (not a directory)")
    try:
        _, playback = _usb_stream_cards(root)
    except Exception as exc:  # noqa: BLE001 -- an unreadable check is a failure
        raise RuntimeError(f"cannot verify playback card {card}: {root} unreadable ({exc})") from exc
    for row in playback:
        if row.get("card") == f"card{card}":
            return f"card{card} ({row.get('name', '?')})"
    seen = ", ".join(f"{r.get('card')}={r.get('name')}" for r in playback) or "none"
    raise RuntimeError(
        f"playback card {card} is not a USB playback card under {root}; playback cards seen: {seen}"
    )


def _aplay_b64(audio_b64: str) -> str:
    """Play one base64 wav on the measured USB speaker via aplay. Not proof
    sound came out; UNVERIFIED until Juniper hears it (issue #5031's follow-
    through, acceptance check 2). Returns the device string it played on, so
    the playback_done report names what accepted the bytes.

    Review round 2: an unset ORION_BODY_AUDIO_CARD refuses outright. The old
    fallthrough to ALSA's default (the Pi jack or HDMI) exited 0 and Hub wrote
    playback_device_accepted plus a line verdict for sound nobody in the car
    could hear -- the same failure mode _resolve_play_card exists to close,
    reached by leaving one key out of .env instead of by a moved card number.
    There is no "alsa-default" device string anymore: every accepted row names
    a measured USB playback card."""
    env = dict(os.environ)
    card = env.get(ALSA_CARD_ENV, "").strip()
    if not card:
        raise RuntimeError(
            f"{ALSA_CARD_ENV} is unset: refusing to play to ALSA's default "
            "(the Pi jack or HDMI) where nobody in the car can hear it"
        )
    device = _resolve_play_card(card, env)
    args = ["aplay", "-q", "-D", f"plughw:{card},0"]
    proc = subprocess.run(
        args,
        input=base64.b64decode(audio_b64),
        timeout=CLIP_MAX_SEC * 4,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"aplay exit {proc.returncode}")
    return device


async def _sleep_or_stop(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
