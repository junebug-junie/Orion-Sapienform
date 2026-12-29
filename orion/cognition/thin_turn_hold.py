"""What a thin turn's workers would write down as Orion's, kept back until Hub says it answered with that stance.

The thin turn (orion/hub/thin_turn.py) asks for a stance and may throw it away: it escalates, runs out of time, or
Juniper takes her message back. The unified turn then asks again. If the first stance had already marked Orion's
attention, beliefs or thought, one message would count as two. So orion-thought and orion-cortex-exec hold those writes
here, and do them when Hub publishes ``orion:thin_turn:kept``. Then they carry the chat turn's own id. A stance nobody
answered with is never written after ``HOLD_SEC``, and leaves memory when the next thin turn comes: no message is needed
for that, so a Hub that stopped leaves nothing either.

Records of cost and of the run itself (gateway, exec grammar, cognition trace, recall telemetry, reasoning call) are not
held: the work was done. They carry the thin request's own id.

In this process only. A restart in the seconds between, or a lost message, loses the writes of one kept turn. The decision
itself is therefore not held here: Hub has it, and publishes it (``orion:thought:artifact``). The chat row is Hub's too.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import Any, Awaitable, Callable, Mapping, Union

from orion.llm.routes import is_thin_turn_route
from orion.schemas.thin_turn import ThinTurnKeptV1

logger = logging.getLogger("orion.cognition.thin_turn_hold")

THIN_TURN_KEPT_CHANNEL = "orion:thin_turn:kept"
THIN_TURN_KEPT_KIND = "thin.turn.kept.v1"
# How long Hub waits for a thin stance, from her message on (orion/hub/thin_turn.py says where the number comes from). It is
# here because orion-thought hands it to the gateway: a stance nobody waits for must not take the card from the full turn.
THIN_STANCE_WAIT_SEC = 60.0
# Well past the longest thin turn: both waits in orion/hub/thin_turn.py and the deeper turn's start. A test holds the two apart.
HOLD_SEC = 300.0
MAX_TURNS = 256

# Called with Hub's message and a connected bus. It reads the chat turn's id from the message.
Write = Callable[[ThinTurnKeptV1, Any], Union[Awaitable[Any], Any]]

_held: dict[str, tuple[float, list[tuple[str, Write]]]] = {}
# Hub's word, for a write that comes after it: a trace reaches each cortex-exec lane on a channel of its own.
_kept: dict[str, tuple[float, ThinTurnKeptV1, Any]] = {}
_late: set["asyncio.Future[Any]"] = set()    # asyncio holds a task only weakly


def _drop_old(now: float) -> None:
    for key in [k for k, (since, _) in _held.items() if now - since > HOLD_SEC]:
        _, writes = _held.pop(key)
        logger.info("thin_turn_dropped thin_corr=%s writes=%s", key, ",".join(what for what, _ in writes))
    for key in [k for k, (since, *_) in _kept.items() if now - since > HOLD_SEC]:
        del _kept[key]


async def _do(what: str, write: Write, kept: ThinTurnKeptV1, bus: Any) -> bool:
    try:
        result = write(kept, bus)
        if inspect.isawaitable(result):
            await result
        return True
    except Exception:  # noqa: BLE001 -- she has her answer; what is missing is in the log
        logger.warning("thin_turn_kept_write_failed corr=%s what=%s", kept.correlation_id, what, exc_info=True)
        return False


def hold(thin_correlation_id: Any, what: str, write: Write) -> None:
    now = time.monotonic()
    _drop_old(now)
    key = str(thin_correlation_id)
    if key in _kept:
        _, kept, bus = _kept[key]
        task = asyncio.ensure_future(_do(what, write, kept, bus))
        _late.add(task)
        task.add_done_callback(_late.discard)
        return
    if key not in _held:
        while len(_held) >= MAX_TURNS:    # oldest first
            _held.pop(next(iter(_held)))
        _held[key] = (now, [])
    _held[key][1].append((what, write))


def held_for_thin_turn(ctx: Mapping[str, Any], what: str, write: Write) -> bool:
    """True when this request is a thin turn's and ``write`` now waits for Hub's word. False: the caller writes as always."""
    if not is_thin_turn_route(ctx.get("llm_route")):
        return False
    hold(ctx.get("correlation_id"), what, write)
    return True


async def keep(kept: ThinTurnKeptV1, bus: Any) -> int:
    """Hub answered with this stance: do its writes, once. Returns how many were done. One that fails does not stop the rest."""
    now = time.monotonic()
    _drop_old(now)
    while len(_kept) >= MAX_TURNS:
        _kept.pop(next(iter(_kept)))
    _kept[kept.thin_correlation_id] = (now, kept, bus)
    _, writes = _held.pop(kept.thin_correlation_id, (0.0, []))
    done = 0
    for what, write in writes:
        done += await _do(what, write, kept, bus)
    if writes:
        logger.info("thin_turn_kept corr=%s thin_corr=%s writes=%s/%s", kept.correlation_id, kept.thin_correlation_id, done, len(writes))
    return done


def reset_for_tests() -> None:
    _held.clear()
    _kept.clear()
