"""Who is at the car. Hub's own answer, for one drive at a time.

A drive is one lease of the car's body. It has its own chat session, so nothing said there reaches Juniper's thread, and hers does not
reach it. Until somebody says who is there, a clip is somebody's words: speaker ``unknown``, listener ``unknown``.

Two things change that, and the newest one counts:
- The Talk panel on Juniper's page (``choose``): just her, a name, or "I don't know". It is the only way to her own context.
- Somebody says who they are, out loud (``CarTurn.heard``). That can only close her context, never open it, and it never makes words
  Juniper's: ``_who_that_is`` is the one place that says so.

The choice ends with the lease. It comes from Hub's own state (this file, and the body state the car's bridge publishes), never from a
field of the message. Before anything is said there, ``CarTurn.may_say`` asks whether it still fits who is there. All of it is behind HUB_LISTENER_FENCE_ENABLED.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, "The car door".
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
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
_TURNS_TOLD = 8
_UNSAID_SHOWN_SEC = 600.0    # a private reply that was not said: how long her page shows it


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
    spoke_at: int = 0                     # the last message with words in it
    ids: dict[str, int] = field(default_factory=dict)    # how many people gave each name on this drive

    @property
    def session_id(self) -> str:
        return f"car-{self.key}"

    def new_person(self, name: str) -> str:
        """The id of somebody who gives this name now. Two people with one name are two ids, so neither gets the other's lines."""
        base = car_speaker(name)
        if not self.leased:
            return f"{base}:{uuid.uuid4().hex[:8]}"    # nothing is remembered between two messages without a lease
        self.ids[base] = self.ids.get(base, 0) + 1
        return base if self.ids[base] == 1 else f"{base}:{self.ids[base]}"


def listener_of(speaker: str, there: list[str], *, just_her: bool) -> ListenerV1:
    """Who hears the reply. The one place that says it. Only the Talk panel makes it Juniper alone."""
    if just_her:
        return juniper_alone()
    if speaker in (SPEAKER_JUNIPER, SPEAKER_UNKNOWN):
        return ListenerV1(kind="unknown")
    return decide_listener(speaker=speaker, hearers=there)


def _who_that_is(drive: Drive, name: str) -> tuple[str, SpeakerBasis]:
    """Whose words these are, after somebody said this name. "I am Juniper", said out loud, does not make them hers, not for memory,
    the clocks or the day letter: anybody can say it. They are an unknown person's, and the name is kept only so that Orion can use it.
    Juniper is being asked about this. To change it, change this function."""
    if car_speaker(name) == SPEAKER_JUNIPER:
        return SPEAKER_UNKNOWN, "none"
    return drive.new_person(name), "said_so"


_drives: dict[str, Drive] = {}
_shown: dict[str, deque] = {}             # what was said on a drive, for her page and for a turn with her alone. Memory only.
_unsaid: deque = deque(maxlen=20)         # private replies that were not said, because who is there had changed. For her page. Memory only.
_turn_ids: dict[str, deque] = {}          # the last turns of each drive: who a press of "Don't keep" is told to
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


def keeps_words(lease: Optional[str]) -> bool:
    """May what was said on this lease's drive be stored? For a record that belongs to no message. The drive is the line's own: another
    one can be running by the time it is written. Nobody knows what was chosen for a drive that is not here, so nothing of it is kept."""
    return not on() or (str(lease or "") in _drives and not _drives[str(lease)].no_write)


class CarTurn:
    """One message from the car, or one line Orion starts there. What it is taken as is set when it comes in. While it waits, the
    person before it can say who they are; ``refresh`` takes that in when its turn starts."""

    def __init__(self, drive: Drive, *, own_line: bool = False, speaks: bool = True) -> None:
        drive.seq += 1
        if speaks and not own_line:
            drive.spoke_at = drive.seq
        self.drive, self.seq, self.own_line = drive, drive.seq, own_line
        self.session_id, self.no_write = drive.session_id, drive.no_write
        self._claimed = False
        self.listened = False    # the stance has read the words, so a name in them is known
        self._unsaid = False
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

    def not_kept(self) -> bool:
        """Asked right before anything is stored: the panel can be used while the turn runs."""
        return self.no_write or self.drive.no_write

    def may_say(self, words: str = "", *, to_anybody: bool = False) -> bool:
        """Asked right before anything is said at the car. True while the drive is the same and those it was written for are still those
        who hear it. A line for Juniper alone also waits for no newer words: they can be somebody else's, and nobody has read them yet.
        ``to_anybody``: a line that was written as for an unknown person. ``words``: a whole reply; a private one that is not said goes to
        her page instead."""
        drive, live = self.drive, _lease()
        holds = live == drive.key or (live is None and not drive.leased)
        if holds and not to_anybody and self.listener.kind != "unknown":
            now = _drives.get(drive.key, drive)
            holds = listener_of(now.speaker, now.there, just_her=now.just_her) == self.listener
            if not self.fenced:
                holds = holds and now.spoke_at <= max(self.seq, now.pressed_at)
        if not holds:
            logger.info("car_door_not_said session=%s listener=%s", self.session_id, self.listener.kind)
            self.not_said(words)
        return holds

    def not_said(self, words: str) -> None:
        """A private reply that was not said, or not to its end: her page shows the whole of it."""
        if words.strip() and not self.fenced and not self._unsaid:
            self._unsaid = True
            _unsaid.append({"content": words, "ts": datetime.now(timezone.utc).isoformat(), "at": time.monotonic()})

    def voice(self, words: str = "", *, to_anybody: bool = False) -> "Voice":
        return Voice(self, words, to_anybody=to_anybody)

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
        self.listened = True
        if self.own_line or self._claimed or claim is None:
            return False
        name = said_name(claim, transcript)
        if name is None:
            logger.info("car_door_claim_not_in_the_words session=%s", self.session_id)
            return False
        self._claimed = True
        given = car_speaker(name)
        if given == (car_speaker(self.name) if self.name else self.speaker):
            return False    # the same person says it again. Also Juniper, when the panel says it is her
        drive, before = self.drive, self.listener
        speaker, basis = _who_that_is(drive, name)
        there = sorted({*drive.there, *([SPEAKER_JUNIPER] if not self.fenced else []), speaker})
        self.speaker, self.name, self.basis = speaker, name, basis
        self.listener = listener_of(speaker, there, just_her=False)
        if self.seq > max(drive.named_at, drive.pressed_at):
            drive.speaker, drive.name, drive.basis, drive.there, drive.just_her = speaker, name, basis, there, False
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
        if turn_id in _turn_ids.get(drive.key, ()):
            _turn_ids[drive.key].remove(turn_id)    # its run is over
        if self._told and self._told not in drive.told:
            drive.told.append(self._told)
            await _save(drive)
        if self.not_kept() or not drive.leased:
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


class Voice:
    """One reply on its way to the car: the question that is asked before each part of it (``may_say``). Once the answer was no, it stays
    no, so what was held back cannot come out after the next press of the panel."""

    def __init__(self, turn: CarTurn, words: str, *, to_anybody: bool) -> None:
        self._turn, self._words, self._to_anybody, self._over = turn, words, to_anybody, False

    def __call__(self) -> bool:
        self._over = self._over or not self._turn.may_say(self._words, to_anybody=self._to_anybody)
        return not self._over

    @property
    def private(self) -> bool:
        """For Juniper alone. The car does not play such a part again after it was cut off: whoever speaks now can be somebody else."""
        return not self._turn.fenced and not self._to_anybody

    def stop(self) -> None:
        """The car did not play a part of it to its end, or did not say so in time."""
        self._over = True
        self._turn.not_said(self._words)


def runs(turn: CarTurn, turn_id: str) -> None:
    """A turn from the car starts under this id. A press of "Don't keep" goes to the governor for each of them (``choose``)."""
    _turn_ids.setdefault(turn.drive.key, deque(maxlen=_TURNS_TOLD)).append(turn_id)
    for old in list(_turn_ids)[:-_DRIVES_KEPT]:
        _turn_ids.pop(old, None)


async def _tell_the_governor(drive: Drive) -> bool:
    """The turns that may still run at the car are not kept from here on. False: for one of them nobody confirmed it."""
    import scripts.main
    from scripts import interjections
    from scripts.settings import settings

    bus = getattr(scripts.main, "rpc_bus", None) or getattr(scripts.main, "bus", None)
    heard = await asyncio.gather(*(interjections.keep_nothing(turn_id, bus=bus, settings=settings) for turn_id in _turn_ids.get(drive.key, ())))
    return all(heard)


async def message(connection_id: str, *, speaks: bool = True) -> CarTurn:
    """``speaks``: whether there are words in it. The car's program also says hello."""
    return CarTurn(await drive_now(connection_id), speaks=speaks)


async def orions_own_line(connection_id: str) -> CarTurn:
    return CarTurn(await drive_now(connection_id), own_line=True)


class NoDrive(Exception):
    """There is no drive to choose for."""


class OtherDrive(Exception):
    """The page showed another drive than the one that runs now."""


async def choose(*, drive_id: str, who: Optional[Choice] = None, name: Optional[str] = None, keep: Optional[bool] = None) -> dict[str, Any]:
    """The Talk panel. ``drive_id``: the drive the page showed when it was used. ValueError: not a name. NoDrive: no live lease, or its
    record cannot be read."""
    drive = await drive_now()
    if not drive.leased:
        raise NoDrive
    if drive.key != drive_id:
        raise OtherDrive
    if who is not None:
        shown = shown_name(name or "") if who == "name" else None
        if who == "name" and shown is None:
            raise ValueError("Give a name of one to four words.")
        if shown and car_speaker(shown) == SPEAKER_JUNIPER:
            raise ValueError("For Juniper alone, use Just me.")
        speaker = drive.new_person(shown) if shown else SPEAKER_JUNIPER if who == "just_me" else SPEAKER_UNKNOWN
        drive.speaker, drive.name, drive.just_her = speaker, shown, who == "just_me"
        drive.basis = "none" if who == "unknown" else "said_so"
        drive.there = [] if who == "unknown" else [speaker]
        drive.seq += 1
        drive.pressed_at = drive.seq
    told = True
    if keep is not None:
        drive.no_write = not keep
        if drive.no_write:
            _shown.pop(drive.key, None)
            _unsaid.clear()
    saved = await _save(drive)
    if keep is False:
        told = await _tell_the_governor(drive)
    return {**_state(drive), "saved": saved, "told": told}


def _state(drive: Drive) -> dict[str, Any]:
    who: Choice = "just_me" if drive.just_her else "unknown" if drive.speaker == SPEAKER_UNKNOWN else "name"
    fresh = time.monotonic() - _UNSAID_SHOWN_SEC
    return {"on": True, "live": drive.leased, "drive": drive.key if drive.leased else None, "who": who, "name": drive.name, "said_out_loud": drive.named_at > drive.pressed_at,
            "keep": not drive.no_write, "unsaid": [{k: line[k] for k in ("content", "ts")} for line in _unsaid if line["at"] > fresh],
            "lines": [{k: line[k] for k in ("role", "who", "name", "content", "ts")} for line in _shown.get(drive.key, ())]}


async def state() -> dict[str, Any]:
    return _state(await drive_now()) if on() else {"on": False}


__all__ = ["CarTurn", "Choice", "Drive", "NoDrive", "OtherDrive", "Voice", "choose", "drive_now", "keeps_words", "listener_of", "message", "on", "orions_own_line", "runs", "session_now", "state"]
