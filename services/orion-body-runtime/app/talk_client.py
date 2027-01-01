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
import fcntl
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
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
        capture_ended_fn: Callable[[], Optional[float]] = lambda: None,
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
        self._capture_ended_fn = capture_ended_fn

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
            recv_task = asyncio.create_task(pump_replies(ws, self._play_fn, stop))
            try:
                while not stop.is_set():
                    if recv_task.done():
                        raise ConnectionError("Hub closed the socket")    # run_forever connects again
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
                    ended_at = self._capture_ended_fn()
                    async with send_lock:
                        msg.update(speech_ended(ended_at))
                        await ws.send(json.dumps(msg))
                    logger.info("talk_client_clip_sent b64_chars=%d", len(clip))
            finally:
                recv_task.cancel()


def speech_ended(ended_at: Optional[float]) -> dict:
    """What Hub's page sends too: how long before this send her speech ended, on our own clock. Without it Hub can only
    count from the message's arrival. Nothing is sent when the end is not known."""
    if ended_at is None:
        return {}
    return {"speech_ended_ms_ago": max(0, round((time.monotonic() - ended_at) * 1000))}


async def pump_replies(ws: Any, play_fn: Callable[[str], Any], stop: asyncio.Event, *,
                       on_frame: Optional[Callable[[dict], None]] = None,
                       on_played: Optional[Callable[[dict, bool], None]] = None) -> None:
    """Read the socket and play what Hub sends, one clip at a time and in order. Reading goes on while a clip plays, so a
    continuer (Hub's short chime) can be dropped when something newer is already here. ``on_frame`` sees every
    frame, ``on_played`` every clip once its report is out, with whether the speaker took it."""
    player = _Player(ws, play_fn, on_played)
    playing = asyncio.create_task(player.run())
    try:
        while not stop.is_set():
            raw = await ws.recv()
            try:
                msg = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
            if on_frame is not None:
                on_frame(msg)
            if msg.get("audio_response") or msg.get("kind") == "tts_finished":
                player.add(msg)
                await asyncio.sleep(0)  # the player gets its turn, however fast frames come
            elif msg.get("kind") == "tts_drop":
                player.drop(msg.get("correlation_id"))
            elif msg.get("error"):
                logger.info("talk_client_hub_error error=%r", msg.get("error"))
    except asyncio.CancelledError:
        await _end(playing)
        raise
    except Exception as exc:  # noqa: BLE001 -- the outer loop reconnects
        logger.warning("talk_client_recv_error err=%s", exc)
    player.add(None)  # what has arrived is still played
    try:
        await playing
    except asyncio.CancelledError:
        await _end(playing)
        raise


async def _end(task: asyncio.Task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


class _Player:
    """Plays one socket's clips. A reply holds the speaker from its first part to its last, so two replies on two sockets
    follow each other and never mix."""

    def __init__(self, ws: Any, play_fn: Callable[[str], Any], on_played: Optional[Callable[[dict, bool], None]]) -> None:
        self._ws, self._play_fn, self._on_played = ws, play_fn, on_played
        self._items: asyncio.Queue = asyncio.Queue()
        self._clips_waiting = 0
        self._left_out: Any = None
        self._dropped: deque = deque(maxlen=50)    # replies Hub took back, and private ones that were cut off
        self._sounding: Any = None
        self._speaker = _Speaker()

    def add(self, msg: Optional[dict]) -> None:
        if msg is not None and msg.get("audio_response"):
            self._clips_waiting += 1
        self._items.put_nowait((msg, time.monotonic()))

    def drop(self, corr: Any) -> None:
        """Hub: nothing more of this reply may be heard here. What waits is not played, what sounds stops, what was cut off stays off."""
        if corr:
            self._dropped.append(corr)
            if self._sounding == corr:
                _silence.set()

    async def run(self) -> None:
        try:
            while True:
                msg, arrived = await self._items.get()
                if msg is None:
                    return
                if not msg.get("audio_response"):
                    self._speaker.release()  # tts_finished: no more parts, also when the last one was never made
                    continue
                self._clips_waiting -= 1
                await self._clip(msg, arrived)
        finally:
            self._speaker.release()

    async def _clip(self, msg: dict, arrived: float) -> None:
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
        # A continuer or a line Orion says on autopilot: about right now, so it plays at once or not at all, and gives way.
        continuer = _gives_way(msg)
        between_parts = self._speaker.held
        # The next part of the same line is nothing newer, and after a part that was left out the rest makes no sense.
        more, left_out = _more_parts(msg), self._left_out == corr and bool(msg.get("chunk_index"))
        skip = "dropped" if continuer and corr in self._dropped else "part_left_out" if continuer and left_out else _continuer_skip_reason(
            msg, waited=time.monotonic() - arrived, newer_clip=self._clips_waiting > (1 if more else 0))
        if msg.get("aside") and not skip and between_parts:
            skip = "speaker_busy"    # never between the parts of a reply
        if continuer and not skip and not self._speaker.take():
            skip = "speaker_busy"
        if skip:
            report["reason"] = skip
            logger.info("talk_client_continuer_skipped reason=%s", skip)
        else:
            # A reply waits for the reply before it, and for her to finish speaking. Only Hub drops one, and a part for Juniper alone
            # (``ends_if_cut``) ends when somebody presses Talk: who speaks then can be somebody else.
            while True:
                while not continuer and corr not in self._dropped:
                    talks = mic_open.is_set()
                    if talks and msg.get("ends_if_cut"):
                        self._dropped.append(corr)
                    elif not talks and self._speaker.take():
                        break
                    else:
                        await asyncio.sleep(_SPEAKER_LOOK_S)
                if corr in self._dropped:
                    report["reason"] = "dropped"
                    break
                if await self._sound(msg, report):
                    break
                if continuer:
                    report["reason"] = "dropped" if corr in self._dropped else "mic_open"
                    break
                if msg.get("ends_if_cut"):
                    self._dropped.append(corr)
                # She pressed Talk while this part sounded. It plays again, from its start, when she has finished.
            if report.get("reason") == "dropped":
                logger.info("talk_client_reply_dropped part=%s", msg.get("chunk_index"))
            if report.get("reason") == "dropped" or not (between_parts if continuer else _more_parts(msg)):
                self._speaker.release()
        if continuer and report.get("reason"):
            self._left_out = corr
        try:
            await self._ws.send(json.dumps(report))
        except Exception as exc:  # noqa: BLE001
            logger.warning("talk_client_playback_report_failed err=%s", exc)
        if self._on_played is not None:
            if report.get("reason") == "dropped" and not continuer:
                self._on_played({"correlation_id": corr}, True)    # the speaker did not fail, and the answer was not played to its end
            else:
                self._on_played(msg, report["ok"])

    async def _sound(self, msg: dict, report: dict) -> bool:
        """False when it was cut off because she started to speak, or Hub dropped it."""
        _silence.clear()
        self._sounding = msg.get("correlation_id")
        # Play, then tell Hub whether aplay accepted the bytes.
        # Hub starts the quiet on that report, not on its own send.
        # Accepted is still not proof she heard it.
        clip = asyncio.create_task(asyncio.to_thread(self._play_fn, msg["audio_response"]))
        try:
            played_on = await asyncio.shield(clip)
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
        except CutOff:
            return False
        except asyncio.CancelledError:
            await asyncio.gather(clip, return_exceptions=True)  # aplay runs on: the speaker is free when it ends
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("talk_client_playback_failed err=%s", exc)
        finally:
            self._sounding = None
        return True


def _more_parts(msg: dict) -> bool:
    index, total = msg.get("chunk_index"), msg.get("chunk_total")
    return isinstance(index, int) and isinstance(total, int) and index + 1 < total


_SPEAKER_LOOK_S = 0.1
SPEAKER_LOCK = os.path.join(tempfile.gettempdir(), "orion-body-speaker.lock")
MIC_LOCK = os.path.join(tempfile.gettempdir(), "orion-body-mic.lock")


def _try_lock(path: str, how: int) -> Any:
    """The locked file. False when someone else has it, None when a lock can not be had here at all."""
    handle = None
    try:
        handle = open(path, "a")
        fcntl.flock(handle, how | fcntl.LOCK_NB)
        return handle
    except OSError as exc:
        if handle is not None:
            handle.close()
        if isinstance(exc, BlockingIOError):
            return False
        logger.warning("talk_client_lock_failed path=%s err=%s", path, exc)
        return None


class _Speaker:
    """The car's one speaker. The daemon's Talk threads and the ``app.cli talk`` processes all play on it, and a second
    aplay on a busy card fails, which would lose that part of the reply. The lock is a file, so it holds between processes
    and ends with the process that had it."""

    def __init__(self) -> None:
        self._file: Any = None

    @property
    def held(self) -> bool:
        return self._file is not None

    def take(self) -> bool:
        if self._file is None:
            got = _try_lock(SPEAKER_LOCK, fcntl.LOCK_EX)
            if got is False:
                return False
            self._file = got    # None: better heard without the lock than not at all
        return True

    def release(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class _Mic:
    """Set while arecord runs in any process here (app.cli._capture_loop, app.talk_once.record_clip). Orion's voice must not
    get into her clip: a continuer is dropped, a reply waits, and one that sounds is cut off and played again."""

    def __init__(self) -> None:
        self._file: Any = None

    def set(self) -> None:
        for _ in range(100):    # is_set() elsewhere has it for a moment
            if self._file is not None:
                break
            self._file = _try_lock(MIC_LOCK, fcntl.LOCK_EX) or None
            time.sleep(0 if self._file else 0.005)

    def is_set(self) -> bool:
        got = self._file is not None or _try_lock(MIC_LOCK, fcntl.LOCK_SH)
        if got is True:
            return True
        if got:
            got.close()
        return got is False

    def clear(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def open_quietly(self) -> None:
        """set(), and back only when a clip that was sounding has had the time to stop."""
        self.set()
        speaker = _Speaker()
        if speaker.take():
            speaker.release()
        else:
            time.sleep(4 * _MIC_LOOK_S)


_MIC_LOOK_S = 0.05
mic_open = _Mic()
_silence = threading.Event()    # the clip that sounds now was dropped. One speaker, so one clip at a time


class CutOff(Exception):
    """The mic opened while this clip sounded, or Hub dropped it."""


# As long as Hub's page waits (static/js/quick-ack.js): an ack for the voice that speaks, a mutter for nothing.
ASIDE_PLAY_WITHIN_SEC = {"ack": 12.0, "mutter": 1.0}


def _gives_way(msg: dict) -> bool:
    return msg.get("kind") == "continuer" or bool(msg.get("aside"))


def _continuer_skip_reason(msg: dict, *, waited: float, newer_clip: bool) -> Optional[str]:
    """Why a continuer must stay silent now, or None. A clip of a reply is always played, if need be later."""
    if not _gives_way(msg):
        return None
    if mic_open.is_set():
        return "mic_open"
    if newer_clip:
        return "newer_clip"
    limit = ASIDE_PLAY_WITHIN_SEC.get(msg.get("aside"), msg.get("play_within_sec"))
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
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, env=env)
    data: Optional[bytes] = base64.b64decode(audio_b64)
    until = time.monotonic() + CLIP_MAX_SEC * 4
    while True:
        try:
            proc.communicate(data, timeout=_MIC_LOOK_S)
            break
        except subprocess.TimeoutExpired:
            data = None    # aplay has it already
        cut = mic_open.is_set() or _silence.is_set()
        if cut or time.monotonic() > until:
            proc.kill()
            proc.wait()
            raise CutOff() if cut else RuntimeError(f"aplay ran past {CLIP_MAX_SEC * 4} s")
    if proc.returncode != 0:
        raise RuntimeError(f"aplay exit {proc.returncode}")
    return device


async def _sleep_or_stop(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
