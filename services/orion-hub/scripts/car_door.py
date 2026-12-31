"""Who is at the car. Hub's own answer, for one drive at a time.

A drive is one lease of the car's body. It has its own chat session, so nothing said there reaches Juniper's thread, and hers does not
reach it. Until somebody says who is there, a clip is somebody's words: speaker ``unknown``, listener ``unknown``.

Two things change that, and the newest one counts:
- The Talk panel on Juniper's page (``choose``): just her, a name, or "I don't know". It is the only way to her own context.
- Somebody says who they are, out loud (``CarTurn.heard``). That can only close her context, never open it.

The choice ends with the lease. It comes from Hub's own state (this file, and the body state the car's bridge publishes), never from a
field of the message. All of it is behind HUB_LISTENER_FENCE_ENABLED.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, "The car door".
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from orion.common_ground.spoken_name import car_speaker, said_name, shown_name
from orion.schemas.listener import AtTheDoorV1, ListenerV1, SpokenNameV1, decide_listener, is_fenced, juniper_alone
from orion.schemas.said import SPEAKER_JUNIPER, SPEAKER_ORION, SPEAKER_UNKNOWN, SaidV1, SpeakerBasis

logger = logging.getLogger("orion-hub.car_door")

Choice = Literal["just_me", "name", "unknown"]

_KEY = "orion:hub:car_door:"
_TTL_SEC = 24 * 3600        # longer than any lease; the key only has to outlive a Hub restart
_DRIVES_KEPT = 4
_LINES_SHOWN = 40


@dataclass
class Drive:
    key: str                              # the lease, or the socket when no lease is live
    leased: bool
    speaker: str = SPEAKER_UNKNOWN
    name: Optional[str] = None
    basis: SpeakerBasis = "none"
    just_her: bool = False                # the panel says Juniper is there alone
    there: list[str] = field(default_factory=list)    # everyone who was named since the panel was last used
    no_write: bool = False
    told: list[str] = field(default_factory=list)     # speakers who heard that nothing here is hidden from Juniper
    seq: int = 0                          # counts messages and changes, so an older message cannot undo a newer change
    named_at: int = 0                     # the message that last said who is there
    pressed_at: int = 0                   # the last use of the panel

    @property
    def session_id(self) -> str:
        return f"car-{self.key}"


def listener_of(speaker: str, there: list[str], *, just_her: bool) -> ListenerV1:
    """Who hears the reply. The one place that says it.

    "I am Juniper", said out loud, does not open her context: anybody can say it, and only the Talk panel is hers. To change that,
    change this function."""
    if just_her:
        return juniper_alone()
    if speaker in (SPEAKER_JUNIPER, SPEAKER_UNKNOWN):
        return ListenerV1(kind="unknown")
    return decide_listener(speaker=speaker, hearers=there)


_drives: dict[str, Drive] = {}
_shown: dict[str, deque] = {}             # what was said on a drive, for her page and for a turn with her alone. Memory only.
_save_lock = asyncio.Lock()


def on() -> bool:
    from scripts.settings import settings

    return getattr(settings, "HUB_LISTENER_FENCE_ENABLED", False) is True


def _lease() -> Optional[str]:
    from scripts.explore_talk import clock, lease_speakable

    state = clock._lease_state()
    live, _why = lease_speakable(state)
    return str(state.orion_session.lease_id) if live else None


def _redis() -> Any:
    import scripts.main
    from orion.hub.chat_turn_idempotency import _redis_of

    return _redis_of(getattr(scripts.main, "bus", None))


async def _save(drive: Drive) -> bool:
    if not drive.leased:
        return True
    async with _save_lock:    # what is written is what is true when it is written, so two saves cannot end in the older one
        try:
            await _redis().set(_KEY + drive.key, json.dumps(asdict(drive)), ex=_TTL_SEC)
            return True
        except Exception as exc:  # noqa: BLE001 -- it holds in memory; only a Hub restart would lose it
            logger.warning("car_door_save_failed lease=%s err=%s", drive.key, type(exc).__name__)
            return False


async def _drive_of(lease: str) -> Drive:
    if lease in _drives:
        return _drives[lease]
    try:
        raw = await _redis().get(_KEY + lease)
        found = Drive(**json.loads(raw)) if raw else Drive(key=lease, leased=True)
    except Exception as exc:  # noqa: BLE001
        # Nobody can say what was chosen for this drive. So nobody is known and nothing is kept, and the next message asks again.
        logger.warning("car_door_read_failed lease=%s err=%s", lease, type(exc).__name__)
        return Drive(key=lease, leased=False, no_write=True)
    drive = _drives.setdefault(lease, found)
    for old in list(_drives)[:-_DRIVES_KEPT]:
        _drives.pop(old, None)
        _shown.pop(old, None)
    return drive


async def drive_now(connection_id: str = "") -> Drive:
    lease = _lease()
    return await _drive_of(lease) if lease else Drive(key=connection_id or "none", leased=False)


def session_now() -> Optional[str]:
    """The session a clock line goes to: the live lease's, or none."""
    lease = _lease()
    return f"car-{lease}" if lease else None


def keeps_words() -> bool:
    """May what is said on the drive that is running now be stored? For a record that belongs to no message."""
    lease = _lease() if on() else None
    return lease is None or (lease in _drives and not _drives[lease].no_write)


class CarTurn:
    """One message from the car, or one line Orion starts there. What it is taken as is set when it comes in. While it waits, the
    person before it can say who they are; ``refresh`` takes that in when its turn starts."""

    def __init__(self, drive: Drive, *, own_line: bool = False) -> None:
        drive.seq += 1
        self.drive, self.seq, self.own_line = drive, drive.seq, own_line
        self.session_id, self.no_write = drive.session_id, drive.no_write
        self._claimed = False
        self._told: Optional[str] = None
        self._take()

    def _take(self) -> None:
        drive = self.drive
        self.speaker, self.name, self.basis = drive.speaker, drive.name, drive.basis
        self.listener = listener_of(drive.speaker, drive.there, just_her=drive.just_her)

    @property
    def fenced(self) -> bool:
        return is_fenced(self.listener)

    @property
    def said(self) -> SaidV1:
        """The Said fields of this message's row: the same decision the listener came from."""
        return SaidV1(speaker=self.speaker, speaker_basis=self.basis, door="car")

    def refresh(self) -> None:
        """When the turn starts, after any wait. What changed since can close her context, never open it. Words said before the panel
        was used keep the speaker they had."""
        drive = self.drive
        self.no_write = self.no_write or drive.no_write
        if drive.pressed_at > self.seq:
            if not drive.just_her and self.listener != listener_of(drive.speaker, drive.there, just_her=False):
                self.listener = ListenerV1(kind="unknown")
        elif drive.pressed_at < drive.named_at < self.seq:
            self._take()

    async def heard(self, claim: Optional[SpokenNameV1], transcript: str) -> bool:
        """The stance says this person said who they are. True when that changes who hears the reply. Once per turn."""
        if self.own_line or self._claimed or claim is None:
            return False
        name = said_name(claim, transcript)
        if name is None:
            logger.info("car_door_claim_not_in_the_words session=%s", self.session_id)
            return False
        self._claimed = True
        speaker = car_speaker(name)
        if self.speaker == speaker:
            return False    # also Juniper, when the panel says it is her
        drive, before = self.drive, self.listener
        there = sorted({*drive.there, *([SPEAKER_JUNIPER] if not self.fenced else []), speaker})
        self.speaker, self.name, self.basis = speaker, name, "said_so"
        self.listener = listener_of(speaker, there, just_her=False)
        if self.seq > max(drive.named_at, drive.pressed_at):
            drive.speaker, drive.name, drive.basis, drive.there, drive.just_her = speaker, name, "said_so", there, False
            drive.named_at = self.seq
            await _save(drive)
        logger.info("car_door_named session=%s listener=%s", self.session_id, self.listener.kind)
        return self.listener != before

    def facts(self) -> AtTheDoorV1:
        """What Orion is told about the person, in a fenced turn. Juniper knows that nothing here is hidden from her."""
        tell = not self.own_line and self.speaker not in (SPEAKER_JUNIPER, *self.drive.told)
        self._told = self.speaker if tell else None
        return AtTheDoorV1(speaker=self.speaker, name=self.name, own_line=self.own_line, tell_not_hidden=tell)

    async def replied(self, *, turn_id: str, words: str, reply: str) -> None:
        """Orion answered. The person was told, if this turn was asked to tell them; and her page can show what was said."""
        drive = self.drive
        if self._told and self._told not in drive.told:
            drive.told.append(self._told)
            await _save(drive)
        if self.no_write or drive.no_write or not drive.leased:
            return
        lines = _shown.setdefault(drive.key, deque(maxlen=_LINES_SHOWN))
        at = datetime.now(timezone.utc).isoformat()
        for role, who, text in (("user", self.speaker, "" if self.own_line else words), ("assistant", SPEAKER_ORION, reply)):
            if text.strip():
                lines.append({"role": role, "who": who, "name": self.name if role == "user" else None, "content": text, "ts": at,
                              "turn_id": turn_id, "with_her_alone": not self.fenced})

    def lines_with_her_alone(self) -> list[dict[str, Any]]:
        """What was said on this drive while only Juniper was there, for the context of a turn with her alone."""
        return [{k: line[k] for k in ("role", "content", "ts", "turn_id")} for line in _shown.get(self.drive.key, ())
                if line["with_her_alone"]] if not self.fenced else []


async def message(connection_id: str) -> CarTurn:
    return CarTurn(await drive_now(connection_id))


async def orions_own_line(connection_id: str) -> CarTurn:
    return CarTurn(await drive_now(connection_id), own_line=True)


class NoDrive(Exception):
    """There is no drive to choose for."""


async def choose(*, who: Optional[Choice] = None, name: Optional[str] = None, keep: Optional[bool] = None) -> dict[str, Any]:
    """The Talk panel. ValueError: not a name. NoDrive: no live lease, or its record cannot be read."""
    drive = await drive_now()
    if not drive.leased:
        raise NoDrive
    if who is not None:
        shown = shown_name(name or "") if who == "name" else None
        speaker = {"just_me": SPEAKER_JUNIPER, "unknown": SPEAKER_UNKNOWN}.get(who) or (car_speaker(shown) if shown else None)
        if speaker is None:
            raise ValueError("Give a name of one to four words.")
        if who == "name" and speaker == SPEAKER_JUNIPER:
            raise ValueError("For Juniper alone, use Just me.")
        drive.speaker, drive.name, drive.just_her = speaker, shown, who == "just_me"
        drive.basis = "none" if who == "unknown" else "said_so"
        drive.there = [] if who == "unknown" else [speaker]
        drive.seq += 1
        drive.pressed_at = drive.seq
    if keep is not None:
        drive.no_write = not keep
        if drive.no_write:
            _shown.pop(drive.key, None)
    return {**_state(drive), "saved": await _save(drive)}


def _state(drive: Drive) -> dict[str, Any]:
    who: Choice = "just_me" if drive.just_her else "unknown" if drive.speaker == SPEAKER_UNKNOWN else "name"
    return {"on": True, "live": drive.leased, "who": who, "name": drive.name, "said_out_loud": drive.named_at > drive.pressed_at,
            "keep": not drive.no_write,
            "lines": [{k: line[k] for k in ("role", "who", "name", "content", "ts")} for line in _shown.get(drive.key, ())]}


async def state() -> dict[str, Any]:
    return _state(await drive_now()) if on() else {"on": False}


__all__ = ["CarTurn", "Choice", "Drive", "NoDrive", "choose", "drive_now", "keeps_words", "listener_of", "message", "on", "orions_own_line", "session_now", "state"]
