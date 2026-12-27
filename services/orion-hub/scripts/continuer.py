"""The continuer: a short soft chime that says her voice was heard, before any reply exists.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md ("Continuer"). A spoken message used to
get no sound until Orion's whole reply was ready, which can take minutes. Now the surface that heard her plays one
chime within about two seconds of the end of her speech, and shows a small mark.

It is a sound and never a voice. Nothing speaks as Orion before Orion has read the message: Orion objected to that,
and Juniper decided it on 2026-12-27.

What it is not:

* Not chat. It never enters the page's history, ``chat_history_log``, memory or a prompt. It is one row in
  ``hub_spoken_continuer`` (manual_migration_hub_spoken_continuer_v1.sql), ``kind = 'continuer'``, with when her
  speech ended, when Hub had the transcript, when the chime played, and on which surface.
* Not a step of the turn. It starts beside the turn when the transcript exists. Every failure here is a log line and
  a ``failed`` row, never a failed turn.
* Not made by a service. The sound is computed here once, at import, so it plays also when no speech can be made.

Hub decides whether the chime is sent. The surface decides whether it may still play (static/js/continuer.js, and
services/orion-body-runtime/app/talk_client.py for the car): never over a voice, never after the reply, never late.
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import struct
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Literal, Mapping, Optional, get_args
from uuid import uuid4

logger = logging.getLogger("orion-hub.continuer")

SpokenSurface = Literal["hub_desktop", "hub_embodiment", "car", "unknown"]
SPOKEN_SURFACES: tuple[str, ...] = get_args(SpokenSurface)
# sent: on its way, and the surface may still say what became of it. no_report: it never said, so nobody knows.
ContinuerStatus = Literal["sent", "played", "skipped", "failed", "no_report"]
CONTINUER_STATUSES: tuple[str, ...] = get_args(ContinuerStatus)
# Why there is no report. overdue: none came in time. connection_closed: its page or car went away first.
# too_many_open: it was the oldest of _OPEN_MAX. hub_restarted: the Hub that sent it is gone.
NoReportWhy = Literal["overdue", "connection_closed", "too_many_open", "hub_restarted"]
# Whose word there is for the moment her speech ended: the surface's, or only the time her message came in at Hub.
SpeechEndFrom = Literal["surface", "arrival"]
SPEECH_ENDS_FROM: tuple[str, ...] = get_args(SpeechEndFrom)

ID_PREFIX = "continuer-"
_OPEN_MAX = 256
# A chime starts within HUB_CONTINUER_PLAY_WITHIN_SEC (3 s) or never, and lasts under a second. A report that takes two
# minutes is lost, not slow.
NO_REPORT_AFTER_SEC = 120.0
_REASON_MAX = 64

_RATE = 24_000
# (starts at, Hz, share of the peak): two soft notes, a fifth apart, in the middle of what a small speaker can play.
_NOTES = ((0.0, 587.33, 0.7), (0.09, 880.0, 0.7))
_PEAK = 0.2    # about -14 dBFS: well under a voice


@dataclass(frozen=True)
class Chime:
    sound_key: str
    wav: bytes
    duration_sec: float

    @property
    def audio_b64(self) -> str:
        return base64.b64encode(self.wav).decode("ascii")


def _make_chime(seconds: float = 0.42, *, attack: float = 0.02, release: float = 0.12) -> Chime:
    """16-bit mono PCM in a wav, which browsers and aplay both take. It starts and ends at zero, so there is no click."""
    total = int(seconds * _RATE)
    wave_sum = []
    for i in range(total):
        t, value = i / _RATE, 0.0
        for start, hz, share in _NOTES:
            since = t - start
            if since > 0:
                rise = 0.5 - 0.5 * math.cos(math.pi * min(1.0, since / attack))
                value += share * rise * math.exp(-since / 0.14) * math.sin(2 * math.pi * hz * since)
        left = (total - 1 - i) / _RATE
        wave_sum.append(value * (0.5 - 0.5 * math.cos(math.pi * min(1.0, left / release))))
    loudest = max(abs(v) for v in wave_sum)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_RATE)
        wav.writeframes(b"".join(struct.pack("<h", round(v / loudest * _PEAK * 32767)) for v in wave_sum))
    return Chime("chime", out.getvalue(), total / _RATE)


CHIME = _make_chime()


class ContinuerStore:
    """One row per spoken message. Writes run on one thread of their own, in order, so neither the turn nor the event
    loop waits for the database, and an outcome never overtakes its own insert."""

    def __init__(self, *, engine_getter: Optional[Callable[[], Any]] = None) -> None:
        self._engine_getter = engine_getter
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="continuer-store")

    def _engine(self) -> Any:
        if self._engine_getter is not None:
            return self._engine_getter()
        from scripts.pg_engine import get_engine

        return get_engine()

    def _run(self, sql: str, params: Dict[str, Any], after: Optional[Callable[[int], None]] = None) -> None:
        """``after`` gets the number of rows the statement changed."""
        try:
            import sqlalchemy

            engine = self._engine()
            if engine is None:
                return
            with engine.begin() as conn:
                changed = conn.execute(sqlalchemy.text(sql), params).rowcount
            if after is not None:
                after(changed)
        except Exception as exc:  # noqa: BLE001 -- a missing row must not cost her the turn
            logger.warning("continuer_store_failed id=%s err=%s", params.get("continuer_id"), exc)

    def insert(self, **row: Any) -> None:
        self._thread.submit(
            self._run,
            "insert into hub_spoken_continuer (continuer_id, kind, correlation_id, session_id, surface, "
            "speech_ended_at, speech_end_from, heard_at, sent_at, status, reason, sound_key, audio_ms) values (:continuer_id, "
            "'continuer', :correlation_id, :session_id, :surface, :speech_ended_at, :speech_end_from, :heard_at, :sent_at, "
            ":status, :reason, :sound_key, :audio_ms)", row)

    def outcome(self, continuer_id: str, *, status: str, reason: Optional[str], played_at: Optional[datetime]) -> None:
        # Only a clip that is still "sent" can get an outcome: the first one counts. So a row closed as no_report never
        # turns into "played" later; what came too late is one log line.
        def after(changed: int) -> None:
            if not changed:
                logger.info("continuer.report_ignored id=%s status=%s reason=%s: the row is closed", continuer_id, status, reason)
        self._thread.submit(
            self._run,
            "update hub_spoken_continuer set status = :status, reason = :reason, played_at = :played_at "
            "where continuer_id = :continuer_id and status = 'sent'",
            {"continuer_id": continuer_id, "status": status, "reason": reason, "played_at": played_at}, after)

    def close_unreported(self, why: NoReportWhy, *, sent_before: datetime) -> None:
        """Close every row still "sent" from before then, also one whose own close did not reach the database."""
        def after(changed: int) -> None:
            if changed:
                logger.info("continuer.no_report count=%d reason=%s", changed, why)
        self._thread.submit(
            self._run,
            "update hub_spoken_continuer set status = 'no_report', reason = :why "
            "where status = 'sent' and sent_at < :sent_before", {"why": why, "sent_before": sent_before}, after)


@dataclass
class _Sent:
    connection_id: str
    duration_sec: float
    stored: bool


def spoken_surface(data: Mapping[str, Any], *, is_car: bool) -> str:
    """Where she spoke. The car is known from its checked socket, never from what the message says."""
    if is_car:
        return "car"
    ctx = data.get("surface_context")
    name = ctx.get("surface") if isinstance(ctx, Mapping) else None
    return name if name in ("hub_desktop", "hub_embodiment") else "unknown"


def speech_end_of(data: Mapping[str, Any], received_at: datetime) -> tuple[datetime, SpeechEndFrom]:
    """When she stopped speaking, and who said so. The surface says how long before sending that was, so its clock does
    not matter. One that says nothing leaves only the arrival here, which is later: such a row looks faster than it was."""
    ms = data.get("speech_ended_ms_ago")
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not 0 <= ms <= 60_000:
        return received_at, "arrival"
    return received_at - timedelta(milliseconds=float(ms)), "surface"


class Continuers:
    """Which spoken message gets a continuer, and what became of each one."""

    def __init__(self, *, store: ContinuerStore) -> None:
        self.store = store
        self.no_report_after_sec = NO_REPORT_AFTER_SEC
        self._newest: Dict[str, int] = {}  # connection -> how many spoken messages it has sent
        self._sent: Dict[str, _Sent] = {}

    def spoken_message(self, connection_id: str) -> int:
        """She spoke again on this connection. A continuer of an earlier message that is not out yet stays silent."""
        self._newest[connection_id] = self._newest.get(connection_id, 0) + 1
        return self._newest[connection_id]

    async def acknowledge(
        self, *, connection_id: str, ticket: int, send: Callable[[Dict[str, Any]], Any], surface: str,
        correlation_id: str, client_turn_id: Optional[str], session_id: Optional[str], speech_ended: tuple[datetime, SpeechEndFrom],
        heard_at: datetime, voice_on: bool, speaker_busy: bool, over: Callable[[], bool], play_within_sec: float,
        save: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Send the mark, with the chime when it may play. Returns the frame, or None when nothing was sent.
        Never raises: the caller runs this beside a turn."""
        try:
            continuer_id = f"{ID_PREFIX}{uuid4()}"
            reason = None
            if over():
                reason = "turn_over"
            elif not voice_on:
                reason = "voice_off"
            elif ticket != self._newest.get(connection_id):
                reason = "newer_message"
            elif speaker_busy:
                reason = "voice_busy"
            chime = None if reason else CHIME
            # correlation_id is the continuer's own id: the car echoes it back in its playback report, and the
            # chime must never be read as a part of the reply.
            frame: Dict[str, Any] = {
                "kind": "continuer", "continuer_id": continuer_id, "correlation_id": continuer_id,
                "turn_correlation_id": correlation_id, "client_turn_id": client_turn_id, "surface": surface,
            }
            if chime is not None:
                frame.update(audio_response=chime.audio_b64, play_within_sec=play_within_sec,
                             tts_meta={"content_type": "audio/wav", "duration_sec": chime.duration_sec})
                # Before the send, so a report that comes back at once finds it.
                while len(self._sent) >= _OPEN_MAX:
                    self._no_report(next(iter(self._sent)), "too_many_open")
                self._sent[continuer_id] = _Sent(connection_id, chime.duration_sec, save)
                asyncio.get_running_loop().call_later(self.no_report_after_sec, self._overdue, continuer_id)
            status = "sent" if chime is not None else "skipped"
            sent_at = datetime.now(timezone.utc)
            if save:
                # Before the send: a report can come back while the send is still finishing.
                self.store.insert(
                    continuer_id=continuer_id, correlation_id=correlation_id, session_id=session_id, surface=surface,
                    speech_ended_at=speech_ended[0], speech_end_from=speech_ended[1], heard_at=heard_at,
                    sent_at=sent_at if chime is not None else None, status=status, reason=reason,
                    sound_key=chime.sound_key if chime is not None else None,
                    audio_ms=int(chime.duration_sec * 1000) if chime is not None else None)
            told = reason != "turn_over" and await send(frame) is not False
            if chime is not None and not told:
                self._sent.pop(continuer_id, None)
                status, reason = "failed", "page_gone"
                if save:
                    self.store.outcome(continuer_id, status=status, reason=reason, played_at=None)
            logger.info("continuer.%s surface=%s corr=%s id=%s reason=%s after_speech_ms=%d", status, surface, correlation_id,
                        continuer_id, reason, (sent_at - speech_ended[0]).total_seconds() * 1000)
            return frame if told else None
        except Exception as exc:  # noqa: BLE001 -- the turn goes on whatever happened here
            logger.warning("continuer_failed corr=%s err=%s", correlation_id, exc, exc_info=True)
            return None

    def not_heard(self, *, surface: str, correlation_id: str, session_id: Optional[str],
                  speech_ended: tuple[datetime, SpeechEndFrom], reason: str) -> None:
        """She spoke and Hub got no words out of it. The page shows the error; this row keeps the message in the count."""
        try:
            self.store.insert(
                continuer_id=f"{ID_PREFIX}{uuid4()}", correlation_id=correlation_id, session_id=session_id,
                surface=surface, speech_ended_at=speech_ended[0], speech_end_from=speech_ended[1],
                heard_at=datetime.now(timezone.utc), sent_at=None, status="skipped", reason=reason, sound_key=None,
                audio_ms=None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("continuer_failed corr=%s err=%s", correlation_id, exc, exc_info=True)

    @staticmethod
    def is_id(value: Any) -> bool:
        return isinstance(value, str) and value.startswith(ID_PREFIX)

    def report(self, connection_id: str, message: Mapping[str, Any], *, from_car: bool = False) -> None:
        """What a surface did with the chime. A page says so when it starts. The car says so when it has ended, so its
        own length is taken off.

        The first word counts. One that comes after the row was closed (no_report) changes nothing: the row says that Hub
        did not know in time, which stays true, and the late word is a log line."""
        continuer_id = message.get("correlation_id") if from_car else message.get("continuer_id")
        sent = self._sent.get(continuer_id) if self.is_id(continuer_id) else None
        if sent is None or sent.connection_id != connection_id:
            if self.is_id(continuer_id):
                logger.info("continuer.report_ignored id=%s conn=%s: not open on this connection", continuer_id[:_REASON_MAX], connection_id)
            return
        self._sent.pop(continuer_id, None)
        if not sent.stored:
            return
        now = datetime.now(timezone.utc)
        reason = str(message.get("reason") or "")[:_REASON_MAX] or None
        if from_car:
            status = "played" if message.get("ok") is True else ("skipped" if reason else "failed")
            played_at = now - timedelta(seconds=sent.duration_sec)
            reason = reason or (None if status == "played" else "aplay_failed")
        else:
            status = message.get("status") if message.get("status") in ("played", "skipped", "failed") else "failed"
            played_at = now
        self.store.outcome(continuer_id, status=status, reason=None if status == "played" else reason,
                           played_at=played_at if status == "played" else None)

    def forget_connection(self, connection_id: str) -> None:
        self._newest.pop(connection_id, None)
        for continuer_id in [k for k, v in self._sent.items() if v.connection_id == connection_id]:
            self._no_report(continuer_id, "connection_closed")

    def hub_started(self) -> None:
        """The Hub that sent a chime before now is gone, and with it the only list a report could be matched to."""
        self.store.close_unreported("hub_restarted", sent_before=datetime.now(timezone.utc))

    def _no_report(self, continuer_id: str, why: NoReportWhy) -> bool:
        sent = self._sent.pop(continuer_id, None)
        if sent is not None and sent.stored:
            try:
                self.store.outcome(continuer_id, status="no_report", reason=why, played_at=None)
            except Exception as exc:  # noqa: BLE001 -- this also runs while a socket is cleaned up
                logger.warning("continuer_store_failed id=%s err=%s", continuer_id, exc)
        return sent is not None

    def _overdue(self, continuer_id: str) -> None:
        if self._no_report(continuer_id, "overdue"):
            self.store.close_unreported(
                "overdue", sent_before=datetime.now(timezone.utc) - timedelta(seconds=self.no_report_after_sec))


continuers = Continuers(store=ContinuerStore())
