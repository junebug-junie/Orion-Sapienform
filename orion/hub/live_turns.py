"""The Hub's list of chat turns running right now (issue #4932: Orion's chat turn asks the car for a move).

A unified turn runs inside this Hub process (`execute_unified_turn`). While it runs, its correlation id is
here with one fact the Hub decided itself at the start: `browser_turn_outside_docker`. That is all of:
`utterance_origin == "juniper"`, a browser `surface_context` (`is_browser_surface_turn`) that is not the
retro game panel, and a caller outside Docker's address pools at the turn's ingress (the websocket or
/api/chat; scripts/docker_caller_guard.py). It is NOT proof that Juniper typed it: any process on the host
itself (loopback) can post /api/chat with a surface_context it wrote. What it does stop is a turn started
from a container, such as Orion's sandbox in the harness governor.

`POST /api/body/move` reads this list. The turn's own Bash sends only the id. Only the Hub's turn code
writes here. Limits: a turn id is not a secret (it is in the Hub's logs), and Orion's turns all run as root
in one container, so this list is a guard against moves nobody asked for, not a security boundary. The
barrier is on the Pi: a session Juniper armed at the car and RC activity in the last 600 s.

In memory, one uvicorn process. A Hub restart empties it, and the turns it held die with it, so a
stale entry cannot outlive its turn. An entry older than MAX_TURN_AGE_S is treated as gone anyway.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

# The longest a chat turn runs in practice is the harness's own ceiling (well under 30 min). Past this an
# entry is a leak, never a live turn.
MAX_TURN_AGE_S = 1800.0
# Orion's own full turns (curiosity, take-ons) may run as long as the motor allows: HARNESS_FCC_TIMEOUT_SEC (7200), plus its start and finish.
LONGEST_TURN_S = 9000.0
# Moves one turn may SEND (refusals before sending do not count). A loop in one turn stops here.
MAX_MOVES_PER_TURN = 3


logger = logging.getLogger("orion.hub.live_turns")


@dataclass
class LiveTurn:
    correlation_id: str
    browser_turn_outside_docker: bool
    started_mono: float
    # Juniper's Hub chat too, but the deeper turn behind a short reply. It has all the rights of her chat turn but one: it
    # can not set the car moving, because she may have moved on. browser_turn_outside_docker is false for it.
    deeper_turn: bool = False
    # Her words came from the car itself (its microphone, or text typed there). Her chat too, but it can not set
    # the car moving or steer it (it can stop a roam), and it has no right over a pursuit. browser_turn_outside_docker is false for it.
    at_the_car: bool = False
    origin: str = ""          # utterance_origin as the turn started ("" when none): for refusal logs
    moves_sent: int = 0
    move_in_flight: bool = False
    # Set by stop() when Juniper hits stop or the websocket drops. lookup then returns None.
    # The object stays until opened() exits, so a move that already holds it is not recalled.
    stopped: bool = False
    # Set by saw_run() when the governor answered: did the motor run, and what outside content it took in ([] none, None unknown).
    ran: Optional[bool] = None
    outside_content: Optional[list[str]] = None
    second_hand: Optional[list[str]] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


_TURNS: dict[str, LiveTurn] = {}
# Ids stop() hid, kept after the turn entry is dropped, so a late ask still says stopped
# rather than "this turn was never here". A new opened() of the same id clears it.
_STOPPED: dict[str, float] = {}
_GUARD = threading.Lock()
# The turn this task runs. A second turn with the same id (a retry) can replace the entry above while the first one still unwinds.
_CURRENT: contextvars.ContextVar[Optional[LiveTurn]] = contextvars.ContextVar("live_turn", default=None)
# Told once for every turn that leaves the list, however it ended, unless a newer turn with its id took its place: that one tells its own end. Hub registers these at startup (scripts/main.py).
_ON_ENDED: list[Callable[[LiveTurn], None]] = []


def on_ended(tell: Callable[[LiveTurn], None]) -> None:
    if tell not in _ON_ENDED:
        _ON_ENDED.append(tell)


def saw_run(correlation_id: Optional[str], run: object) -> None:
    """Keep what the governor's answer says about how the turn that runs here went. No answer: both stay unknown."""
    turn = _CURRENT.get()
    with _GUARD:
        if turn is None or run is None or turn.correlation_id != str(correlation_id or "").strip():
            return
        turn.ran = bool(getattr(run, "step_count", 0))
        seen = getattr(run, "outside_content", None)
        turn.outside_content = None if seen is None else list(seen)
        sh = getattr(run, "second_hand", None)
        turn.second_hand = None if sh is None else list(sh)


@contextlib.contextmanager
def opened(correlation_id: Optional[str], *, browser_turn_outside_docker: bool, origin: Optional[str] = None,
           deeper_turn: bool = False, at_the_car: bool = False, mono: Callable[[], float] = time.monotonic) -> Iterator[Optional[LiveTurn]]:
    """Hold the turn on the list while the body runs. No id: nothing is listed."""
    cid = str(correlation_id or "").strip()
    if not cid:
        yield None
        return
    turn = LiveTurn(correlation_id=cid, browser_turn_outside_docker=bool(browser_turn_outside_docker),
                    started_mono=mono(), deeper_turn=bool(deeper_turn), at_the_car=bool(at_the_car),
                    origin=str(origin or ""))
    with _GUARD:
        _forget_old_stops(mono())
        _STOPPED.pop(cid, None)
        _TURNS[cid] = turn
    before = _CURRENT.get()
    _CURRENT.set(turn)
    try:
        yield turn
    finally:
        _CURRENT.set(before)
        with _GUARD:
            # A second turn with the same id (a retry) may have replaced this entry: drop only our own.
            ours = _TURNS.get(cid) is turn
            if ours:
                del _TURNS[cid]
        for tell in list(_ON_ENDED) if ours else ():
            try:
                tell(turn)
            except Exception:  # noqa: BLE001 -- a listener never changes how a turn ends
                logger.warning("live_turn_end_not_told corr=%s", cid, exc_info=True)


def _forget_old_stops(now: float) -> None:
    """Drop remembered stops older than MAX_TURN_AGE_S. Caller holds _GUARD.

    A stop that nobody asks about again must not live for the life of the process.
    """
    stale = [k for k, marked in _STOPPED.items() if now - marked > MAX_TURN_AGE_S]
    for k in stale:
        del _STOPPED[k]


def lookup(correlation_id: Optional[str], *, max_age_s: float = MAX_TURN_AGE_S,
           mono: Callable[[], float] = time.monotonic) -> Optional[LiveTurn]:
    """The turn, if it runs now. ``max_age_s``: a chat turn is far under 30 minutes, but Orion's own turns may run for
    LONGEST_TURN_S, so a caller that serves those passes it."""
    cid = str(correlation_id or "").strip()
    if not cid:
        return None
    with _GUARD:
        _forget_old_stops(mono())
        turn = _TURNS.get(cid)
        if turn is None:
            return None
        if mono() - turn.started_mono > max_age_s:  # not deleted: a caller with a longer limit may still ask, and opened() drops it
            return None
        # Stopped, but still unwinding: a later ask is not live. The holder of this object is unaffected.
        if turn.stopped:
            return None
        return turn


def stop(correlation_id: Optional[str], *, mono: Callable[[], float] = time.monotonic) -> bool:
    """Mark the turn stopped. A later lookup is not live. Does not touch a move already claimed.

    No entry: return False and write no tombstone. The turn already ended on its own, so a late
    ask is not_live, not stopped."""
    cid = str(correlation_id or "").strip()
    if not cid:
        return False
    now = mono()
    with _GUARD:
        _forget_old_stops(now)
        turn = _TURNS.get(cid)
        if turn is None or turn.stopped:
            return False
        turn.stopped = True
        _STOPPED[cid] = now
        return True


def is_stopped(correlation_id: Optional[str], *, mono: Callable[[], float] = time.monotonic) -> bool:
    cid = str(correlation_id or "").strip()
    if not cid:
        return False
    now = mono()
    with _GUARD:
        _forget_old_stops(now)
        turn = _TURNS.get(cid)
        if turn is not None and turn.stopped:
            return True
        return cid in _STOPPED


def claim_move(turn: LiveTurn) -> Optional[str]:
    """None and the turn is marked busy, or the reason no move may start now."""
    with turn._lock:
        if turn.move_in_flight:
            return "one_move_at_a_time"
        if turn.moves_sent >= MAX_MOVES_PER_TURN:
            return "move_limit"
        turn.move_in_flight = True
        return None


def finish_move(turn: LiveTurn, *, sent: bool) -> None:
    with turn._lock:
        turn.move_in_flight = False
        if sent:
            turn.moves_sent += 1


def _reset_for_tests() -> None:
    with _GUARD:
        _TURNS.clear()
        _STOPPED.clear()
        _ON_ENDED.clear()


__all__ = ["LONGEST_TURN_S", "LiveTurn", "MAX_MOVES_PER_TURN", "MAX_TURN_AGE_S", "claim_move", "finish_move",
           "is_stopped", "lookup", "on_ended", "opened", "saw_run", "stop"]
