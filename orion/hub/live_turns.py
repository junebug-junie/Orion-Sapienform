"""The Hub's list of chat turns running right now (issue #4932: Orion's chat turn asks the car for a move).

A unified turn runs inside this Hub process (`execute_unified_turn`). While it runs, its correlation id is
here with one fact the Hub decided itself at the start: was this turn typed by Juniper in a Hub browser?
That needs all three: `utterance_origin == "juniper"`, the browser's `surface_context`
(`is_browser_surface_turn`, the promise ledger's rule), and a caller outside Docker networks at the
turn's ingress (the websocket or /api/chat; scripts/docker_caller_guard.py). The third is what stops
Orion's sandbox, which sits on a Docker network, from starting a turn that counts as hers: the client
writes surface_context itself.

`POST /api/body/move` reads this list. The turn's own Bash sends only the id. Only the Hub's turn code
writes here. Limit: a turn id is not a secret; a process that learns the id of her running turn could ask
during it. The Pi's guards (a session she armed at the car, RC activity in the last 300 s) still apply.

In memory, one uvicorn process. A Hub restart empties it, and the turns it held die with it, so a
stale entry cannot outlive its turn. An entry older than MAX_TURN_AGE_S is treated as gone anyway.
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

# The longest a chat turn runs in practice is the harness's own ceiling (well under 30 min). Past this an
# entry is a leak, never a live turn.
MAX_TURN_AGE_S = 1800.0
# Moves one turn may SEND (refusals before sending do not count). A loop in one turn stops here.
MAX_MOVES_PER_TURN = 3


@dataclass
class LiveTurn:
    correlation_id: str
    juniper_browser: bool
    started_mono: float
    moves_sent: int = 0
    move_in_flight: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


_TURNS: dict[str, LiveTurn] = {}
_GUARD = threading.Lock()


@contextlib.contextmanager
def opened(correlation_id: Optional[str], *, juniper_browser: bool,
           mono: Callable[[], float] = time.monotonic) -> Iterator[Optional[LiveTurn]]:
    """Hold the turn on the list while the body runs. No id: nothing is listed."""
    cid = str(correlation_id or "").strip()
    if not cid:
        yield None
        return
    turn = LiveTurn(correlation_id=cid, juniper_browser=bool(juniper_browser), started_mono=mono())
    with _GUARD:
        _TURNS[cid] = turn
    try:
        yield turn
    finally:
        with _GUARD:
            # A second turn with the same id (a retry) may have replaced this entry: drop only our own.
            if _TURNS.get(cid) is turn:
                del _TURNS[cid]


def lookup(correlation_id: Optional[str], *, mono: Callable[[], float] = time.monotonic) -> Optional[LiveTurn]:
    cid = str(correlation_id or "").strip()
    if not cid:
        return None
    with _GUARD:
        turn = _TURNS.get(cid)
        if turn is not None and mono() - turn.started_mono > MAX_TURN_AGE_S:
            del _TURNS[cid]
            return None
        return turn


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


__all__ = ["LiveTurn", "MAX_MOVES_PER_TURN", "MAX_TURN_AGE_S", "claim_move", "finish_move", "lookup", "opened"]
