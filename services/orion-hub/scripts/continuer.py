"""The continuer: a short spoken line that says her voice was heard, before any reply exists.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md ("Continuer"). A spoken message used to
get no sound until Orion's whole reply was ready, which can take minutes. Now the surface that heard her plays one
short clip within about two seconds of the end of her speech, and shows a small "heard you" mark.

What it is not:

* Not a reply, and not Orion's words. Orion has not read the message yet, so no line agrees, promises, looks,
  feels or thinks. The lines are fixed and written without "I". No model is asked.
* Not chat. It never enters the page's history, ``chat_history_log``, memory or a prompt. It is one row in
  ``hub_spoken_continuer`` (manual_migration_hub_spoken_continuer_v1.sql), ``kind = 'continuer'``, with when her
  speech ended, when Hub had the transcript, when the clip played, and on which surface.
* Not a step of the turn. It starts beside the turn when the transcript exists. Every failure here is a log line and
  a ``failed`` row, never a failed turn.

The clips are made once, at Hub start, in the voice Orion's replies use. Making one on demand could wait behind a long
reply: the speech service makes one clip at a time.

Hub decides whether a clip is sent. The surface decides whether it may still play (static/js/continuer.js, and
services/orion-body-runtime/app/talk_client.py for the car): never over a voice, never after the reply, never late.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Literal, Mapping, Optional, get_args
from uuid import uuid4

from orion.schemas.tts import TTSRequestPayload

logger = logging.getLogger("orion-hub.continuer")

SpokenSurface = Literal["hub_desktop", "hub_embodiment", "car", "unknown"]
SPOKEN_SURFACES: tuple[str, ...] = get_args(SpokenSurface)
ContinuerStatus = Literal["sent", "played", "skipped", "failed"]
CONTINUER_STATUSES: tuple[str, ...] = get_args(ContinuerStatus)

# Every line says only that sound arrived as words. A line that could be heard as "yes", "on it" or an opinion does
# not belong here.
CONTINUER_LINES: tuple[tuple[str, str], ...] = (
    ("heard_you", "Heard you."),
    ("came_through", "That came through."),
    ("words_came_through", "Your words came through."),
    ("heard_that", "Heard that."),
)

ID_PREFIX = "continuer-"
# The voice model sometimes adds sound after a very short text. A clip this long is such a one, and is made again.
MAX_CLIP_SEC = 3.0
_CLIP_ATTEMPTS = 3
_WARM_RETRY_SEC = (15.0, 60.0, 300.0)
_OPEN_MAX = 256
_REASON_MAX = 64


@dataclass(frozen=True)
class Clip:
    line_key: str
    text: str
    audio_b64: str
    duration_sec: float


def _voice_of(metadata: Optional[Mapping[str, Any]]) -> Optional[tuple]:
    """What the speech service says it spoke with. None when it does not say."""
    if not isinstance(metadata, Mapping) or not metadata.get("model_name"):
        return None
    return tuple(metadata.get(k) for k in ("model_name", "voice_id", "speaker", "speaker_wav_basename", "speaker_wav_count"))


class ContinuerClips:
    """The fixed lines as audio, kept in this process."""

    def __init__(self) -> None:
        self._clips: Dict[str, Clip] = {}
        self._voice: Optional[tuple] = None
        self._turn = 0
        self._client: Any = None
        self._task: Optional[asyncio.Task] = None

    @property
    def ready(self) -> int:
        return len(self._clips)

    def next(self) -> Optional[Clip]:
        """The next line in the round, so two in a row are never the same. None while no clip exists."""
        have = [self._clips[key] for key, _ in CONTINUER_LINES if key in self._clips]
        if not have:
            return None
        clip = have[self._turn % len(have)]
        self._turn += 1
        return clip

    def start_warming(self, tts_client: Any) -> None:
        self._client = tts_client
        if tts_client is None or (self._task is not None and not self._task.done()):
            return
        self._task = asyncio.create_task(self._warm(), name="continuer-warm")

    def note_voice(self, metadata: Optional[Mapping[str, Any]]) -> None:
        """A reply was just spoken. If the voice is no longer the one the clips have, make them again."""
        voice = _voice_of(metadata)
        if voice is None or self._voice is None or voice == self._voice or self._client is None:
            return
        logger.info("continuer_voice_changed old=%s new=%s", self._voice, voice)
        self._clips, self._voice = {}, None
        self.start_warming(self._client)

    async def _make(self, key: str, text: str) -> bool:
        for _ in range(_CLIP_ATTEMPTS):
            result = await self._client.speak(TTSRequestPayload(text=text))
            seconds = float(result.duration_sec or 0.0)
            if not result.audio_b64 or not 0.0 < seconds <= MAX_CLIP_SEC:
                logger.warning("continuer_clip_refused line=%s duration_sec=%.2f", key, seconds)
                continue
            voice = _voice_of(result.metadata)
            if self._voice is not None and voice != self._voice:
                self._clips = {}  # the voice changed between two lines: never mix two voices
            self._voice = voice
            self._clips[key] = Clip(key, text, result.audio_b64, seconds)
            return True
        return False

    async def _warm(self) -> None:
        """Until every line has a clip. The speech service can be down or still loading when Hub starts."""
        tries = 0
        while True:
            for key, text in CONTINUER_LINES:
                if key in self._clips:
                    continue
                try:
                    await self._make(key, text)
                except Exception as exc:  # noqa: BLE001 -- includes the bus timeout
                    logger.warning("continuer_warm_failed line=%s err=%s", key, exc or type(exc).__name__)
                    break
            if len(self._clips) == len(CONTINUER_LINES):
                logger.info("continuer_warm_done clips=%d voice=%s", len(self._clips), self._voice)
                return
            await asyncio.sleep(_WARM_RETRY_SEC[min(tries, len(_WARM_RETRY_SEC) - 1)])
            tries += 1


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

    def _run(self, sql: str, params: Dict[str, Any]) -> None:
        try:
            import sqlalchemy

            engine = self._engine()
            if engine is None:
                return
            with engine.begin() as conn:
                conn.execute(sqlalchemy.text(sql), params)
        except Exception as exc:  # noqa: BLE001 -- a missing row must not cost her the turn
            logger.warning("continuer_store_failed id=%s err=%s", params.get("continuer_id"), exc)

    def insert(self, **row: Any) -> None:
        self._thread.submit(
            self._run,
            "insert into hub_spoken_continuer (continuer_id, kind, correlation_id, session_id, surface, "
            "speech_ended_at, heard_at, sent_at, status, reason, line_key, audio_ms) values (:continuer_id, 'continuer', "
            ":correlation_id, :session_id, :surface, :speech_ended_at, :heard_at, :sent_at, :status, :reason, :line_key, "
            ":audio_ms)", row)

    def outcome(self, continuer_id: str, *, status: str, reason: Optional[str], played_at: Optional[datetime]) -> None:
        # Only a clip that is still "sent" can get an outcome: the first report is the one that counts.
        self._thread.submit(
            self._run,
            "update hub_spoken_continuer set status = :status, reason = :reason, played_at = :played_at "
            "where continuer_id = :continuer_id and status = 'sent'",
            {"continuer_id": continuer_id, "status": status, "reason": reason, "played_at": played_at})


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


def speech_end_of(data: Mapping[str, Any], received_at: datetime) -> datetime:
    """When she stopped speaking. The page says how long before sending that was, so its clock does not matter."""
    ms = data.get("speech_ended_ms_ago")
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not 0 <= ms <= 60_000:
        return received_at
    return received_at - timedelta(milliseconds=float(ms))


class Continuers:
    """Which spoken message gets a continuer, and what became of each one."""

    def __init__(self, *, clips: ContinuerClips, store: ContinuerStore) -> None:
        self.clips = clips
        self.store = store
        self._newest: Dict[str, int] = {}  # connection -> how many spoken messages it has sent
        self._sent: Dict[str, _Sent] = {}

    def spoken_message(self, connection_id: str) -> int:
        """She spoke again on this connection. A continuer of an earlier message that is not out yet stays silent."""
        self._newest[connection_id] = self._newest.get(connection_id, 0) + 1
        return self._newest[connection_id]

    async def acknowledge(
        self, *, connection_id: str, ticket: int, send: Callable[[Dict[str, Any]], Any], surface: str,
        correlation_id: str, client_turn_id: Optional[str], session_id: Optional[str], speech_ended_at: datetime,
        heard_at: datetime, voice_on: bool, speaker_busy: bool, over: Callable[[], bool], play_within_sec: float,
        save: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Send the mark, with a clip when one may play. Returns the frame, or None when nothing was sent.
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
            clip = None if reason else self.clips.next()
            if clip is None and reason is None:
                reason = "no_clip"
            # correlation_id is the continuer's own id: the car echoes it back in its playback report, and a clip of
            # this must never be read as a part of the reply.
            frame: Dict[str, Any] = {
                "kind": "continuer", "continuer_id": continuer_id, "correlation_id": continuer_id,
                "turn_correlation_id": correlation_id, "client_turn_id": client_turn_id, "surface": surface,
            }
            if clip is not None:
                frame.update(audio_response=clip.audio_b64, tts_source_text=clip.text, play_within_sec=play_within_sec,
                             tts_meta={"content_type": "audio/wav", "duration_sec": clip.duration_sec})
                # Before the send, so a report that comes back at once finds it.
                while len(self._sent) >= _OPEN_MAX:
                    self._sent.pop(next(iter(self._sent)))
                self._sent[continuer_id] = _Sent(connection_id, clip.duration_sec, save)
            status = "sent" if clip is not None else "skipped"
            sent_at = datetime.now(timezone.utc)
            if save:
                # Before the send: a report can come back while the send is still finishing.
                self.store.insert(
                    continuer_id=continuer_id, correlation_id=correlation_id, session_id=session_id, surface=surface,
                    speech_ended_at=speech_ended_at, heard_at=heard_at, sent_at=sent_at if clip is not None else None,
                    status=status, reason=reason, line_key=clip.line_key if clip is not None else None,
                    audio_ms=int(clip.duration_sec * 1000) if clip is not None else None)
            told = reason != "turn_over" and await send(frame) is not False
            if clip is not None and not told:
                self._sent.pop(continuer_id, None)
                status, reason = "failed", "page_gone"
                if save:
                    self.store.outcome(continuer_id, status=status, reason=reason, played_at=None)
            logger.info("continuer.%s surface=%s corr=%s id=%s reason=%s after_speech_ms=%d", status, surface, correlation_id,
                        continuer_id, reason, (sent_at - speech_ended_at).total_seconds() * 1000)
            return frame if told else None
        except Exception as exc:  # noqa: BLE001 -- the turn goes on whatever happened here
            logger.warning("continuer_failed corr=%s err=%s", correlation_id, exc, exc_info=True)
            return None

    def not_heard(self, *, surface: str, correlation_id: str, session_id: Optional[str], speech_ended_at: datetime,
                  reason: str) -> None:
        """She spoke and Hub got no words out of it. The page shows the error; this row keeps the message in the count."""
        try:
            self.store.insert(
                continuer_id=f"{ID_PREFIX}{uuid4()}", correlation_id=correlation_id, session_id=session_id,
                surface=surface, speech_ended_at=speech_ended_at, heard_at=datetime.now(timezone.utc), sent_at=None,
                status="skipped", reason=reason, line_key=None, audio_ms=None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("continuer_failed corr=%s err=%s", correlation_id, exc, exc_info=True)

    @staticmethod
    def is_id(value: Any) -> bool:
        return isinstance(value, str) and value.startswith(ID_PREFIX)

    def report(self, connection_id: str, message: Mapping[str, Any], *, from_car: bool = False) -> None:
        """What a surface did with a clip. A page says so when the clip starts. The car says so when it has ended, so
        the clip's own length is taken off."""
        continuer_id = message.get("correlation_id") if from_car else message.get("continuer_id")
        sent = self._sent.get(continuer_id) if self.is_id(continuer_id) else None
        if sent is None or sent.connection_id != connection_id:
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
            self._sent.pop(continuer_id, None)


continuers = Continuers(clips=ContinuerClips(), store=ContinuerStore())
