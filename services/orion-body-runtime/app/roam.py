"""Free roam on the Pi: the window lease, the camera reflex and the roam driver.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md

What happens, in order:
1. Juniper opens a roam window from the Hub panel (operator op open_window).
   The Pi mints a lease "window:<who>:<uuid>". It is live at once and sits on
   state.orion_session like a session lease.
2. Orion or Juniper starts a roam (roam request, op start). One at a time.
3. About four times a second the driver reads the camera reflex (Retina /nav,
   cached by a worker thread), asks reflex() what to do, and sends one motor
   line that lives 600 ms. If this loop stalls, the car stops by itself.
4. Each stretch of at most 30 s is stored as one PhysicalBodyRoamSegmentV1
   through the durable outbox (event id pbr-<segment_id>).
5. The roam ends on the first cause in RoamEndReason. It never resumes by
   itself. On every end: stop line, last segment, a status with phase "ended".

reflex() is a pure function: same inputs, same outputs, no clock, no I/O. All
the driving rules are there, so they are tested without hardware.

Nothing here is a model. No model supplies a speed: a steer is a lean and a
pace word, and the Pi turns words into speeds from its own table. The table's
numbers are fitted from the body's own motion receipts and CHECKED IN
(orion/embodiment/roam/pace_policy.py) — nothing reads the fit at run time, and
this process has no database to read it from. A number that stops matching the
newest fit is a change to review (scripts/check_body_roam_pace_policy.py), not
a thing that moves under the car.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, get_args

from pydantic import ValidationError

from app.body_state import ROAM_SOURCE, ActiveCommand, _ts
from app.bus import decode_action_request, envelope_json
from app.motion_gate import TELEMETRY_FRESH_S, MotionRequest
from app.serial_protocol import DIST_FAR, MAX_TTL_MS, MotorAck, MotorNak, Senses, Telemetry, format_motor_v2, format_stop
from app.session import (
    ENDED_BY_OPERATOR, REQUEST_MAX_AGE_S, TAKEOVER_WINDOW_S, WINDOW_CLOSED, Lease, _flag, clean_who, new_window_lease,
)
from orion.embodiment.body_motion_table import ROAM_DEFAULT_CEILING, ROAM_PACE_ORDER, ROAM_PACE_SPEEDS
from orion.embodiment.roam import pace_policy
from orion.schemas.physical_body import PhysicalBodyOutcomeV1
from orion.schemas.physical_body_roam import (
    ROAM_FREE_SECTORS, ROAM_MAX_SECONDS, ROAM_SENSE_COLUMNS, ROAM_SENSE_TRACE_MAX_ROWS, ROAM_TRACE_MAX_SAMPLES, ROAM_WINDOW_MAX_MIN, OperatorOp,
    PhysicalBodyOperatorReplyV1, PhysicalBodyOperatorRequestV1, PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamSegmentV1, PhysicalBodyRoamStatusV1, PhysicalBodyRoamSteerV1,
)

if TYPE_CHECKING:  # the runtime imports this module
    from app.runtime import Runtime

BODY_ID = "orion-body"
OPERATOR_REQUEST_CHANNEL = "orion:physical_body:operator_request"
OPERATOR_REPLY_CHANNEL = "orion:physical_body:operator_reply"
ROAM_REQUEST_CHANNEL = "orion:physical_body:roam:request"
ROAM_STATUS_CHANNEL = "orion:physical_body:roam:status"
ROAM_SEGMENT_CHANNEL = "orion:physical_body:roam:segment"

# --- the loop -------------------------------------------------------------
TICK_S = 0.25               # one decision and one motor line about four times a second
MOTOR_TTL_MS = 600          # a motor line dies after this unless the next one replaces it
SEGMENT_MAX_S = 30.0        # one stored row per stretch of at most this long
STATUS_EVERY_S = 1.0        # status rate while a window is open
ENDED_SHOW_S = 5.0          # a status says phase "ended" this long after a roam ended, then "idle"
DEFAULT_ROAM_S = 600        # roam length when the request names none
# --- what ends a roam -----------------------------------------------------
FRAME_FRESH_S = 0.5         # a camera frame older than this is not used: the car holds
BLIND_END_S = 5.0           # ... and after this long with no fresh frame the roam ends camera_blind
STEER_MAX_AGE_S = 3.0       # a steer asked for longer ago than this is refused: its camera frame is older still
BUS_LOST_S = 10.0           # the bus unreachable this long: STOP could not arrive, so the roam ends
LINK_SILENT_S = 1.0         # no Uno telemetry this long: the roam ends link_lost
ACK_LOST_S = 1.0            # a motor line with no ack this long: the roam ends fault
# --- the eyes (front distance sensor, firmware v2.2) ------------------------
# Measured on the car 2026-12-31, tape from the eyes: 9.9 -> 8, 20.1 -> 20 to 21, 50 -> 50, 100 -> 100 to 102 cm, and
# a chair leg at about 30 -> 31 to 32 (docs/hardware/orion-body-wiring.md). The three distances below are chosen, not
# measured: how far the car rolls on after a stop is UNVERIFIED until a roam with sensor rows is read.
EYES_NOSE_CM = 1            # the camera sticks out 0.6 cm ahead of the eyes: the car's nose is this much nearer
EYES_STOP_CM = 30           # nearer than this: no forward motion (the same as STOP_LINE)
EYES_CLEAR_CM = 40          # ... and the turn in place goes on until this much is open (CLEAR_LINE)
EYES_FULL_CM = 80           # open at least this far: the eyes do not slow the car (FULL_LINE)
EYES_FRESH_S = 0.5          # the nearest reading of this long counts, so one missed ping does not open the way.
                            # No reading in it: the eyes are lost, and the car goes at its slow pace on the camera alone
EYES_END_S = 2.0            # ... and after this long lost the roam ends eyes_lost, when they answered earlier in it.
                            # Chosen, not measured. Eyes that never answered in the roam leave it at the slow pace
# --- the reflex -----------------------------------------------------------
STOP_LINE = 0.25            # free floor ahead below this: no forward motion
CLEAR_LINE = 0.40           # ... and the turn in place goes on until the floor ahead is above this
FULL_LINE = 0.70            # free floor ahead at or above this: the full pace speed
HEADING_GAIN = 0.6          # how hard the car turns toward the freest sector
BIAS_GAIN = 0.6             # how hard a steer's lean turns the car
TURN_CUT = 0.8              # at full turn the inner wheel runs this much slower; the outer wheel never speeds up
BIAS_PICKS_SIDE = 0.3       # a lean at least this strong picks the side of a turn in place
STALL_SHIFT_PX = pace_policy.STALL_SHIFT_PX  # camera shift below this (pixels at 160x120) reads as "the view did not move":
                                            # checked in via pace_policy.py (currently 0.5 standing fallback; clean
                                            # non-coasting still frames read 0.0 px/tick at p95, and live replay at
                                            # 1.42 flipped 15.4% of moving ticks).
STUCK_AFTER_S = 1.5         # motors on and the view still this long: escape
ESCAPE_BACK_S = 0.6         # back up this long ...
ESCAPE_SPIN_S = 0.6         # ... then spin toward the freer side this long
ESCAPES_MAX = 3             # this many escapes ...
ESCAPE_WINDOW_S = 60.0      # ... inside this long ends the roam "stuck"
LEARN_AFTER_S = 1.0         # a speed that shows no shift this long is too slow to move the car
LEARN_STEP = 15             # ... so its pace floor rises by this much, up to the window's ceiling
LEARN_MAX_STEPS = 2         # inside one roam a floor rises at most this many steps above its stored value
AVOID_MAX_S = 4.0           # turning in place this long with no rise in the free floor ahead counts as one escape
AVOID_GAIN = 0.05           # ... a rise of at least this much starts that clock again
LEARN_KEEP_TICKS = 4        # a raised floor is kept only after the camera saw the car move at it this many ticks running
UNMEASURED_END_S = 3.0      # motors on and the camera shift not measured this long: nothing can say "stuck", so the roam ends
LISTEN_LOST_S = 3.0         # a request listener off the bus this long: STOP could not arrive, so the roam ends
# A roam that ended one of these ways was stopped by Juniper's hand. Orion does not start the next one:
# she does (a roam start of hers, or a new window).
HOLDS_ORION = frozenset({"rc_takeover", "stopped_by_juniper"})
# Requests that can put the car in motion. One that was waiting when a stop arrived is refused, not run.
STARTS_MOTION = frozenset({"start", "jog", "open_window"})
STOPPED_FIRST = "stop_arrived_first"

PHASE_CODE = {"cruising": 0, "avoiding": 1, "escaping": 2, "holding": 3}
TERMINAL_STATUSES = frozenset({"rejected", "completed", "interrupted_manual_takeover", "stopped_by_safety",
                               "failed", "timeout", "unknown"})
# Lease end word -> roam end word.
_LEASE_END_TO_ROAM_END = {
    "expired": "window_expired", WINDOW_CLOSED: "window_closed", "estop": "estop", "link_lost": "link_lost",
    "uno_session_changed": "uno_session_changed", "runtime_restart": "runtime_restart",
}


def log(msg: str) -> None:
    print(f"body-runtime {msg}", flush=True)


def _utc(at: datetime) -> datetime:
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class RoamConfig:
    """ORION_BODY_ROAM_ENABLED (ships 1). 0 refuses open_window and roam start."""

    enabled: bool = True

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "RoamConfig":
        e = os.environ if env is None else env
        return cls(enabled=_flag(e.get("ORION_BODY_ROAM_ENABLED"), True))


# ===================================================================== reflex
@dataclass(frozen=True)
class Paces:
    """The speed of each pace word right now: the table, raised by what the Pi learned, under the ceiling."""

    slow: int
    cruise: int
    fast: int
    ceiling: int
    # How far each pace may be raised inside this roam (LEARN_MAX_STEPS above its stored value).
    # None: up to the ceiling.
    slow_max: Optional[int] = None
    cruise_max: Optional[int] = None
    fast_max: Optional[int] = None

    def learn_limit(self, pace: str) -> int:
        """The highest speed learning may try for this pace in this roam. Never above the ceiling."""
        top = getattr(self, f"{pace}_max", None)
        return int(self.ceiling) if top is None else min(int(self.ceiling), int(top))

    def speed(self, pace: str) -> int:
        """A pace is never slower than the pace before it, and never above the ceiling."""
        v = 0
        for name in ROAM_PACE_ORDER:
            v = max(v, int(getattr(self, name)))
            if name == pace:
                break
        return min(int(self.ceiling), v)


def learn_limits(stored: Mapping[str, int]) -> dict[str, int]:
    """Per pace: its stored value (the table, or the stored floor) plus LEARN_MAX_STEPS steps."""
    return {p: max(ROAM_PACE_SPEEDS[p], int(stored.get(p, 0))) + LEARN_MAX_STEPS * LEARN_STEP for p in ROAM_PACE_ORDER}


def paces_from(floors: Mapping[str, int], ceiling: int, stored: Optional[Mapping[str, int]] = None) -> Paces:
    """Table speeds, each raised to its learned floor when one is stored. stored is what the Pi store
    holds (floors may also carry this roam's unproven raises); with none given, floors is taken as stored."""
    lim = learn_limits(floors if stored is None else stored)
    return Paces(ceiling=int(ceiling), **{f"{p}_max": lim[p] for p in ROAM_PACE_ORDER},
                 **{p: max(ROAM_PACE_SPEEDS[p], int(floors.get(p, 0))) for p in ROAM_PACE_ORDER})


@dataclass(frozen=True)
class Reflex:
    """What the reflex remembers between two ticks."""

    phase: str = "holding"                 # cruising | avoiding | escaping | holding
    hold_why: Optional[str] = "start"      # blind | pace | start
    avoid_dir: int = 0                     # -1 turn left, +1 turn right
    still_since: Optional[float] = None    # motors on and the view not moving since then
    escape_started: Optional[float] = None
    escape_dir: int = 0
    escape_times: tuple[float, ...] = ()   # when each recent escape started
    avoid_since: Optional[float] = None    # turning in place since then with no rise in the free floor ahead
    avoid_best: float = 0.0                # the most free floor ahead seen in that turn


@dataclass(frozen=True)
class Seen:
    """One tick's inputs."""

    now: float                                 # monotonic seconds
    free: Optional[tuple[float, ...]]          # nine sectors, left to right; None = no fresh frame
    shift_px: Optional[float] = None           # largest camera shift since the last tick; None = not measured
    bias: float = 0.0                          # the steer in force: -1 hard left .. +1 hard right
    pace: str = "cruise"                       # the steer's pace word, "cruise" with no steer
    last_left: int = 0                         # what the motors were told on the last tick
    last_right: int = 0
    range_cm: Optional[int] = None             # what the eyes read: cm, DIST_FAR = nothing within 2 m, None = no reading
    eyes_lost: bool = False                    # the eyes should read and do not: slow pace only


@dataclass(frozen=True)
class Drive:
    """One tick's outputs."""

    left: int
    right: int
    phase: str
    events: tuple[tuple[str, Any], ...] = ()
    # (pace word, new floor speed) when a speed proved too slow to move the car.
    learned: Optional[tuple[str, int]] = None
    end: Optional[str] = None                  # a RoamEndReason; the driver ends the roam


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _side(d: int) -> str:
    return "left" if d < 0 else "right"


def range_free(range_cm: Optional[int]) -> Optional[float]:
    """What the eyes read, on the camera's scale of free floor ahead (0 to 1), so both go through the same rules:
    EYES_STOP_CM is STOP_LINE, EYES_CLEAR_CM is CLEAR_LINE, EYES_FULL_CM is FULL_LINE, straight lines between.
    None: no reading, so the eyes say nothing."""
    if range_cm is None:
        return None
    if range_cm == DIST_FAR:
        return 1.0
    d = max(0.0, float(range_cm) - EYES_NOSE_CM)
    points = ((0.0, 0.0), (EYES_STOP_CM, STOP_LINE), (EYES_CLEAR_CM, CLEAR_LINE), (EYES_FULL_CM, FULL_LINE))
    for (d0, f0), (d1, f1) in zip(points, points[1:]):
        if d < d1:
            return f0 + (f1 - f0) * (d - d0) / (d1 - d0)
    return 1.0


def reflex(state: Reflex, seen: Seen, paces: Paces) -> tuple[Reflex, Drive]:
    """Decide the phase and the two motor speeds for one tick. Pure.

    Rules, in the order they are applied:
    1. No fresh frame -> hold (motors off). The driver ends the roam after 5 s of this.
    2. Pace "hold" -> hold.
    3. An escape runs to its end: back up, then spin toward the freer side. After the third escape
       inside a minute the roam ends "stuck".
    4. Motors on and the camera view still: after 1 s on open floor (or while turning in place) the
       speed is too slow to move the car, so that pace's floor rises a step. After 1.5 s: escape.
    5. Free floor ahead below the stop line -> avoid: no forward motion, turn in place toward the
       freer side (a strong lean picks the side). It lasts until the floor ahead clears. Turning for
       4 s with no rise in the free floor ahead counts as one escape (so three in a minute end "stuck").
    6. Else cruise: forward speed from the pace word, scaled down as the floor ahead shrinks; turn
       toward the freest sector, leaned by the steer.

    The eyes look straight ahead. Their distance caps the three middle sectors, so "ahead" is the worse
    of what the camera and the eyes say: the eyes can stop the car, and can never open a way the camera
    calls blocked. With the eyes lost the pace is slow, whatever was asked.
    """
    now = seen.now
    ev: list[tuple[str, Any]] = []
    if seen.free is None:
        if not (state.phase == "holding" and state.hold_why == "blind"):
            ev.append(("blind", None))
        return (replace(state, phase="holding", hold_why="blind", still_since=None, escape_started=None,
                        avoid_dir=0, avoid_since=None),
                Drive(0, 0, "holding", tuple(ev)))
    if seen.pace == "hold":
        if not (state.phase == "holding" and state.hold_why == "pace"):
            ev.append(("hold", "pace"))
        return (replace(state, phase="holding", hold_why="pace", still_since=None, escape_started=None,
                        avoid_dir=0, avoid_since=None),
                Drive(0, 0, "holding", tuple(ev)))
    if state.phase == "holding":
        if state.hold_why != "start":
            ev.append(("resume", state.hold_why))
        state = replace(state, phase="cruising", hold_why=None)

    free = tuple(seen.free)
    near = range_free(seen.range_cm)
    eyes_nearer = near is not None and near < min(free[3:6])
    if near is not None:
        free = free[:3] + tuple(min(f, near) for f in free[3:6]) + free[6:]
    pace_now = "slow" if seen.eyes_lost else seen.pace
    slow = paces.speed("slow")
    ahead = min(free[3:6])
    left_free, right_free = _mean(free[:4]), _mean(free[5:])
    freer = -1 if left_free >= right_free else 1   # a tie goes left, as it does for the heading below

    if state.phase == "escaping" and state.escape_started is not None:
        t = now - state.escape_started
        if t < ESCAPE_BACK_S:
            return state, Drive(-slow, -slow, "escaping", tuple(ev))
        if t < ESCAPE_BACK_S + ESCAPE_SPIN_S:
            d = state.escape_dir or freer
            return state, Drive(d * slow, -d * slow, "escaping", tuple(ev))
        recent = tuple(x for x in state.escape_times if now - x <= ESCAPE_WINDOW_S)
        if len(recent) >= ESCAPES_MAX:
            return replace(state, escape_times=recent), Drive(0, 0, "escaping", tuple(ev), end="stuck")
        state = replace(state, phase="cruising", escape_started=None, escape_dir=0, still_since=None,
                        escape_times=recent)

    # Is the car moving? Judged from what the motors were told on the last tick and the camera shift
    # since then. A shift that was not measured (None) is no evidence either way.
    still_since = state.still_since
    if seen.last_left == 0 and seen.last_right == 0:
        still_since = None
    elif seen.shift_px is not None:
        if seen.shift_px < STALL_SHIFT_PX:
            still_since = now if still_since is None else still_since
        else:
            still_since = None

    learned: Optional[tuple[str, int]] = None
    if still_since is not None:
        still_for = now - still_since
        told = max(abs(seen.last_left), abs(seen.last_right))
        turning_in_place = state.phase == "avoiding"
        on_open_floor = state.phase == "cruising" and ahead >= FULL_LINE and seen.last_left > 0 and seen.last_right > 0
        pace = "slow" if turning_in_place else pace_now
        limit = paces.learn_limit(pace)
        if (still_for >= LEARN_AFTER_S and (turning_in_place or on_open_floor)
                and told < limit and paces.speed(pace) < limit):
            # The pace itself must be under the limit, not only what this tick told the motors. On 2026-12-27 a car held
            # by a thing was told 149 of 150 for one tick; that "raise" of 1 stored 150 as the slow pace too.
            # This speed does not move the car. Raise the pace it belongs to and start the clock again.
            # Past the limit (two steps in one roam, or the ceiling) stillness is stuck, not too slow.
            learned = (pace, min(limit, told + LEARN_STEP))
            ev.append(("learned", [pace, learned[1]]))
            still_since = None
        elif still_for >= STUCK_AFTER_S:
            recent = tuple(x for x in state.escape_times if now - x <= ESCAPE_WINDOW_S) + (now,)
            ev.append(("stuck", round(still_for, 2)))
            ev.append(("escape", _side(freer)))
            return (replace(state, phase="escaping", escape_started=now, escape_dir=freer, escape_times=recent,
                            still_since=None, avoid_dir=0, avoid_since=None),
                    Drive(-slow, -slow, "escaping", tuple(ev)))

    if ahead < STOP_LINE or (state.phase == "avoiding" and ahead < CLEAR_LINE):
        d = state.avoid_dir if state.phase == "avoiding" and state.avoid_dir else (
            (-1 if seen.bias < 0 else 1) if abs(seen.bias) >= BIAS_PICKS_SIDE else freer)
        avoid_since, avoid_best = state.avoid_since, state.avoid_best
        if state.phase != "avoiding":
            if eyes_nearer:
                ev.append(("near", seen.range_cm))   # the eyes, not the camera, stopped the car here
            ev.append(("avoid", _side(d)))
            avoid_since, avoid_best = now, ahead
        elif avoid_since is None or ahead >= avoid_best + AVOID_GAIN:
            avoid_since, avoid_best = now, max(ahead, avoid_best)   # the turn is opening the floor: keep going
        elif now - avoid_since >= AVOID_MAX_S:
            # Boxed in: the turn shows nothing new. One escape, counted with the others.
            recent = tuple(x for x in state.escape_times if now - x <= ESCAPE_WINDOW_S) + (now,)
            ev.append(("stuck", round(now - avoid_since, 2)))
            ev.append(("escape", _side(freer)))
            return (replace(state, phase="escaping", escape_started=now, escape_dir=freer, escape_times=recent,
                            still_since=None, avoid_dir=0, avoid_since=None),
                    Drive(-slow, -slow, "escaping", tuple(ev)))
        return (replace(state, phase="avoiding", avoid_dir=d, still_since=still_since, avoid_since=avoid_since,
                        avoid_best=avoid_best),
                Drive(d * slow, -d * slow, "avoiding", tuple(ev), learned=learned))

    base = paces.speed(pace_now)
    scale = max(0.0, min(1.0, (ahead - STOP_LINE) / (FULL_LINE - STOP_LINE)))
    fwd = slow + (base - slow) * scale
    # The freest sector, smoothed over its neighbours. Ties go to the sector nearest straight on.
    smooth = [_mean(free[max(0, i - 1):i + 2]) for i in range(len(free))]
    mid = (len(free) - 1) / 2.0
    best = max(range(len(free)), key=lambda i: (round(smooth[i], 3), -abs(i - mid)))
    heading = (best - mid) / mid
    turn = max(-1.0, min(1.0, HEADING_GAIN * heading + BIAS_GAIN * seen.bias))
    # A turn only slows the inner wheel. So the car never speeds up near a thing, and no wheel is
    # ever told more than the pace speed (which is already under the ceiling).
    inner = fwd * (1 - TURN_CUT * abs(turn))
    left, right = (fwd, inner) if turn >= 0 else (inner, fwd)
    return (replace(state, phase="cruising", avoid_dir=0, still_since=still_since, avoid_since=None),
            Drive(int(round(left)), int(round(right)), "cruising", tuple(ev), learned=learned))


# ====================================================================== inbox
def _peek_op(raw: object) -> Optional[str]:
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        op = json.loads(raw)["payload"]["op"]
    except Exception:  # noqa: BLE001 - not readable here: the control loop logs it
        return None
    return op if isinstance(op, str) else None


class Inbox:
    """Operator and roam requests waiting for the control loop. Filled by the listener threads.

    Three lanes, so a flood cannot lose what matters:
    - stop and close_window are never dropped;
    - a steer replaces the steer that was waiting (the newest wins);
    - everything else waits in a queue of 16; more than that is dropped and counted.

    A stop also cancels what was waiting to start motion (start, jog, open_window): those arrived before
    it, so they must not run after it. The loop answers each of them refused.
    """

    MAX_WAITING = 16
    MAX_URGENT = 64   # a stop is already waiting long before this: one more adds nothing

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._urgent: deque[tuple[str, object]] = deque()
        self._normal: deque[tuple[str, object]] = deque()
        self._steer: Optional[tuple[str, object]] = None
        self._cancelled: deque[tuple[str, object]] = deque(maxlen=self.MAX_WAITING)
        self.dropped = 0
        self.steers_replaced = 0

    def put(self, kind: str, raw: object) -> None:
        op = _peek_op(raw)
        with self._lock:
            if op in ("stop", "close_window"):
                if len(self._urgent) < self.MAX_URGENT:
                    self._urgent.append((kind, raw))
                keep: deque[tuple[str, object]] = deque()
                for item in self._normal:
                    (self._cancelled if _peek_op(item[1]) in STARTS_MOTION else keep).append(item)
                self._normal = keep
            elif kind == "roam" and op == "steer":
                if self._steer is not None:
                    self.steers_replaced += 1
                self._steer = (kind, raw)
            elif len(self._normal) >= self.MAX_WAITING:
                self.dropped += 1
            else:
                self._normal.append((kind, raw))

    def take(self) -> list[tuple[str, object]]:
        """Everything waiting: stops first, then the queue, then the one steer."""
        with self._lock:
            out = list(self._urgent) + list(self._normal)
            if self._steer is not None:
                out.append(self._steer)
            self._urgent.clear()
            self._normal.clear()
            self._steer = None
        return out

    def take_cancelled(self) -> list[tuple[str, object]]:
        """Requests to start motion that a later stop cancelled. They are answered refused, never run."""
        with self._lock:
            out = list(self._cancelled)
            self._cancelled.clear()
        return out


class Outbound:
    """Status and reply lines. Not the durable outbox: a line that cannot go out is dropped.

    With its thread started (the daemon) the control loop never waits on Redis. Without it (tests)
    a line is published at once."""

    def __init__(self, rt: "Runtime") -> None:
        self.rt = rt
        self._q: deque[tuple[str, str]] = deque(maxlen=64)
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.sent = 0
        self.failed = 0

    def put(self, channel: str, body: str) -> None:
        if self._thread is None:
            self._send(channel, body)
            return
        self._q.append((channel, body))
        self._wake.set()

    def _send(self, channel: str, body: str) -> None:
        if self.rt.pub.publish(channel, body):
            self.sent += 1
            self.rt._last_bus_ok = self.rt.mono()
        else:
            self.failed += 1

    def start(self, stop: threading.Event) -> threading.Thread:
        def loop() -> None:
            while not stop.is_set():
                self._wake.wait(0.5)
                self._wake.clear()
                while self._q:
                    try:
                        channel, body = self._q.popleft()
                    except IndexError:
                        break
                    self._send(channel, body)

        self._thread = threading.Thread(target=loop, name="roam-status", daemon=True)
        self._thread.start()
        return self._thread


# ===================================================================== driver
@dataclass
class Steer:
    bias: float
    pace: str
    received_wall: float
    expires_wall: float
    expires_mono: float
    decision_id: Optional[str]


@dataclass
class Segment:
    seq_no: int
    start_wall: float
    start_mono: float
    last_mono: float
    trace: list[list[int]] = field(default_factory=list)
    senses: list[list[Optional[int]]] = field(default_factory=list)
    senses_cut: int = 0      # readings past the row cap, left out
    senses_bad: int = 0      # sensor lines that arrived damaged, dropped
    events: list[list[Any]] = field(default_factory=list)
    on_s: float = 0.0
    shift_total: float = 0.0
    stuck_count: int = 0
    escapes: int = 0
    decision_ids: list[str] = field(default_factory=list)


@dataclass
class Run:
    roam_id: str
    lease_id: str
    started_by: str
    intent: str
    why: Optional[str]
    correlation_id: str
    started_wall: float
    started_mono: float
    ends_wall: float
    ends_mono: float
    uno_session: str
    seg: Segment
    firmware: Optional[str] = None
    reflex: Reflex = field(default_factory=Reflex)
    phase: str = "holding"
    left: int = 0
    right: int = 0
    motors_on: bool = False
    steer: Optional[Steer] = None
    unacked: dict[int, float] = field(default_factory=dict)
    last_tick: float = -1e9
    blind_since: Optional[float] = None
    stuck_count: int = 0
    escapes: int = 0
    segments_stored: int = 0
    # Which decision led the car into trouble (still view, or turning in place): the one in force when it began.
    tick_decision_id: Optional[str] = None     # of the steer in force at the end of the last tick
    in_trouble: bool = False
    turning: bool = False                      # the trouble is a turn in place
    trouble_decision_id: Optional[str] = None
    stuck_decision_ids: list[str] = field(default_factory=list)   # newest last, each once
    lines_sent: int = 0
    # Pace floors raised in this roam and not yet proven: used while it runs, stored only once the
    # camera saw the car move at them. A car held off the floor proves nothing, so nothing is stored.
    trial: dict[str, int] = field(default_factory=dict)
    trial_pinned: bool = False                 # the last raise came with a thing at the nose: never stored
    moving_ticks: int = 0
    unmeasured_since: Optional[float] = None
    close_up: bool = False                     # the last tick's frame was one blurred surface at the nose
    eyes_lost: Optional[bool] = None           # as of the last tick; None before the first one
    eyes_answered: bool = False                # the eyes gave a reading in this roam
    eyes_lost_since: Optional[float] = None


@dataclass
class Ended:
    run: Run
    reason: str
    at_mono: float


Answer = tuple[bool, Optional[str], dict]


class RoamDriver:
    """The window lease ops, the roam loop and its requests. Owned by the Runtime, called on its loop."""

    def __init__(self, rt: "Runtime", cfg: Optional[RoamConfig] = None) -> None:
        self.rt = rt
        self.cfg = cfg or RoamConfig()
        self.run: Optional[Run] = None
        self.ended: Optional[Ended] = None
        self.inbox = Inbox()
        self.out = Outbound(rt)
        # What the eyes read lately: (when, cm). Kept while no roam runs too, so the first tick already knows.
        self._ranges: deque[tuple[float, Optional[int]]] = deque(maxlen=60)
        self.floors: dict[str, int] = {p: v for p, v in rt.store.roam_floors().items() if p in ROAM_PACE_SPEEDS}
        self.requests_bad = 0
        self._last_status = -1e9
        self._had_window = False
        self._deaf_since: Optional[float] = None
        self._talk: Optional[threading.Thread] = None
        self._talk_sending = False    # recording or sending a clip. Listening for its answer does not count.
        self._shown_move: Optional[str] = None   # the single move or jog the last status line was sent for

    # ------------------------------------------------------------- small facts
    @property
    def active(self) -> bool:
        return self.run is not None

    def window(self) -> Optional[Lease]:
        ls = self.rt.lease
        return ls if ls is not None and ls.status == "live" and ls.is_window else None

    def paces(self, ceiling: int) -> Paces:
        trial = self.run.trial if self.run is not None else {}
        return paces_from({p: max(self.floors.get(p, 0), trial.get(p, 0)) for p in ROAM_PACE_ORDER}, ceiling,
                          stored=self.floors)

    def _listening(self, now: float) -> bool:
        """False when a request listener (they carry STOP and close_window) has been off the bus for
        LISTEN_LOST_S. Publishing can still work then, so _bus_ok alone does not see it."""
        if all(getattr(li, "connected", True) for li in self.rt.roam_listeners):
            self._deaf_since = None
            return True
        if self._deaf_since is None:
            self._deaf_since = now
        return now - self._deaf_since < LISTEN_LOST_S

    def _bus_ok(self, now: float) -> bool:
        return bool(self.rt.pub.enabled) and now - self.rt._last_bus_ok <= BUS_LOST_S

    def _nav_raw(self) -> Optional[dict]:
        link = self.rt.retina
        return None if link is None else link.nav()

    def _fresh_nav(self) -> Optional[dict]:
        """The cached camera reflex, or None when the car is blind: no answer yet, the frame is older
        than FRAME_FRESH_S, or the frame is too dark to tell floor from not floor. A lit frame that shows one
        blurred surface (close_up) is not blind: something is at the nose, and its nine sectors read 0."""
        n = self._nav_raw()
        if n is None or (n.get("floor_seen") is not True and n.get("close_up") is not True):
            return None
        age = self.rt.wall() - float(n["ts"])
        if age > FRAME_FRESH_S or age < -FRAME_FRESH_S:
            return None
        return n

    def _range(self, now: float) -> tuple[Optional[int], bool]:
        """(the nearest thing the eyes read in the last EYES_FRESH_S, eyes lost). "Nothing within 2 m" counts only
        when no reading in that time saw a thing: a ping that misses must not open the way."""
        got = [cm for at, cm in self._ranges if 0.0 <= now - at <= EYES_FRESH_S and cm is not None]
        if not got:
            return None, True
        return min((cm for cm in got if cm != DIST_FAR), default=DIST_FAR), False

    def _want_nav(self, on: bool) -> None:
        if self.rt.retina is not None:
            self.rt.retina.nav_wanted = on

    # ------------------------------------------------------------------ window
    def open_window(self, who: object, minutes: int, speed_ceiling: Optional[int] = None) -> Answer:
        """Mint a window lease. Live at once: no RC proof (Juniper's waiver of 2026-12-25)."""
        rt, tr = self.rt, self.rt.tracker
        if not self.cfg.enabled:
            return False, "roam_disabled", {}
        ls = rt.lease
        if ls is not None and ls.armed:
            return False, ("window_already_open" if ls.is_window else "session_already_armed"), {"lease_id": ls.lease_id}
        if rt.pending is not None:
            return False, "command_in_flight", {}
        if rt.demo is not None:
            return False, "rc_sticks_in_use", {}
        if isinstance(minutes, bool) or not isinstance(minutes, int) or not 1 <= minutes <= ROAM_WINDOW_MAX_MIN:
            return False, "minutes_out_of_range", {"max": ROAM_WINDOW_MAX_MIN}
        if not (tr.link_open and tr.link_ready and tr.hello is not None):
            return False, "link_not_ready", {}
        t, age = tr.telemetry, tr.telemetry_age(rt.mono())
        if t is None or age is None or age > TELEMETRY_FRESH_S:
            return False, "telemetry_stale", {}
        if t.mode == "estop" or t.estop == "latched":
            return False, "estop_latched", {}
        cap = rt.speed_cap()
        ceiling = min(cap, ROAM_DEFAULT_CEILING) if speed_ceiling is None else int(speed_ceiling)
        if not 1 <= ceiling <= cap:
            return False, "ceiling_above_firmware_cap", {"speed_cap": cap, "firmware": tr.hello.fw}
        ls = new_window_lease(str(who), minutes=minutes, speed_ceiling=ceiling, uno_session=tr.hello.session,
                              wall=rt.wall(), mono=rt.mono())
        rt.lease = ls
        rt._label = None
        rt._sync_session()
        self._want_nav(True)
        log(f"window opened lease={ls.lease_id} who={ls.who} minutes={minutes} ceiling={ceiling} "
            f"speed_cap={cap} fw={tr.hello.fw}")
        self.publish_status()
        p = self.paces(ceiling)
        return True, None, {"lease_id": ls.lease_id, "expires_at": _ts(ls.expires_wall).isoformat(),
                            "speed_ceiling": ceiling, "speed_cap": cap, "firmware": tr.hello.fw,
                            "paces": {name: p.speed(name) for name in ROAM_PACE_ORDER}}

    def close_window(self) -> Answer:
        """End whatever lease is open: the roam window, else the session armed at the car (live, or still
        waiting for its stick proof). It only ever stops things."""
        ls = self.window()
        if ls is None:
            return self._close_session()
        roam = self.run.roam_id if self.run is not None else None
        self.rt.end_session(WINDOW_CLOSED)   # ends the roam too (on_lease_ended)
        if self.rt.pending is not None:
            self.rt._finish("failed", "window_closed")
        return True, None, {"lease_id": ls.lease_id, "roam_ended": roam}

    def _close_session(self) -> Answer:
        rt, ls = self.rt, self.rt.lease
        if ls is None or not ls.armed:
            return False, "no_window", {}
        if rt.tracker.link_open:
            rt._send(format_stop())   # motors first
        # The lease ends before the move in flight is finished, so its reason is the operator's and not
        # trouble:failed. When the stop line found the port gone, the lease already ended link_lost.
        rt.end_session(ENDED_BY_OPERATOR)
        if rt.pending is not None:
            rt._finish("failed", "session_ended_by_operator")
        log(f"session at the car ended from the panel lease={ls.lease_id} reason={ls.ended_reason}")
        return True, None, {"lease_id": ls.lease_id, "roam_ended": None, "ended_reason": ls.ended_reason}

    def on_lease_ended(self, reason: str) -> None:
        """Called by Runtime.end_session for every lease end. A roam does not outlive its window."""
        self.end(_LEASE_END_TO_ROAM_END.get(reason, "window_closed"), detail=f"lease:{reason}")
        self._want_nav(False)
        rt = self.rt
        if rt.pending is not None and rt.lease is not None and rt.lease.is_window and reason in ("expired", WINDOW_CLOSED):
            # A jog (up to 5 s) or a single move does not outlive the window either.
            rt._finish("failed", "window_expired" if reason == "expired" else "window_closed")

    def stop_now(self) -> Answer:
        """STOP from the panel: motors to zero now, the roam ends, the window stays open."""
        rt = self.rt
        roam = self.run.roam_id if self.run is not None else None
        self.end("stopped_by_juniper")
        ls = self.window()
        if ls is not None:
            ls.orion_hold = "stopped_by_juniper"   # also with no roam running: STOP is STOP
        command = None
        if rt.pending is not None:
            command = rt.pending.req.action_id
            rt._finish("failed", "stopped_by_operator")   # writes the stop line
        elif rt.tracker.link_open:
            rt._send(format_stop())
        log(f"operator stop roam_ended={roam} command_stopped={command}")
        return True, None, {"roam_ended": roam, "command_stopped": command}

    def _force_stop(self, detail: str) -> None:
        """A stop or close_window that could not be read as a valid request (an older Pi image and a new
        field, say). The car stops anyway: the roam ends, a jog or move in flight ends, a stop line goes out."""
        rt = self.rt
        self.end("stopped_by_juniper", detail=detail)
        ls = self.window()
        if ls is not None:
            ls.orion_hold = "stopped_by_juniper"
        if rt.pending is not None:
            rt._finish("failed", "stopped_by_operator")
        elif rt.tracker.link_open:
            rt._send(format_stop())
        log(f"forced stop ({detail})")

    def jog(self, who: object, left: int, right: int, duration_ms: int) -> Answer:
        """One move by Juniper's hand, through the same gate as every command. It becomes a normal
        outcome row (source attended_operator), so she can label it."""
        if not self.cfg.enabled:
            return False, "roam_disabled", {}
        if self.window() is None:
            return False, "no_window", {}
        if self.run is not None:
            return False, "roam_running", {}
        ceiling = int(self.window().speed_ceiling or 0)
        if max(abs(int(left)), abs(int(right))) > ceiling:
            # The window's ceiling holds for her hand too: nothing above it is sent while it is open.
            return False, "above_speed_ceiling", {"speed_ceiling": ceiling}
        action_id = f"jog-{uuid.uuid4().hex}"
        req = MotionRequest(source="attended_operator", action_id=action_id, left=int(left), right=int(right),
                            ttl_ms=min(int(duration_ms), MAX_TTL_MS), correlation_id=str(uuid.uuid4()),
                            who=clean_who(who), via_window=True, total_ms=int(duration_ms))
        adm = self.rt.request_motion(req)
        if not adm.ok:
            return False, f"gate:{adm.reason}", {"action_id": action_id}
        self.window().orion_hold = None   # she is driving again: Orion's moves and roam starts are free
        return True, None, {"action_id": action_id}

    def label(self, action_id: str, label: str, by: object, at: datetime) -> Answer:
        """Juniper's label for a move that already ended. The Pi sends the move's last outcome row
        again with the label on it, under a new outbox id. sql-writer folds it into the same
        embodied_action row. at is when she asked: every label copies the same observed_at, so this is the
        only fact that says which of two labels came later."""
        rows = [(eid, body) for eid, body in self.rt.store.outcome_rows(action_id)
                if not eid.endswith("-witness") and "-label-" not in eid]
        if not rows:
            return False, "action_not_found", {}
        payloads = [json.loads(body)["payload"] for _eid, body in rows]
        final = [p for p in payloads if p.get("status") in TERMINAL_STATUSES]
        if not final:
            return False, "action_in_flight", {}
        data = dict(final[-1], human_label=label, label_by=clean_who(by), labelled_at=_utc(at),
                    traverse_acts=None, retry_after_s=None)
        try:
            out = PhysicalBodyOutcomeV1.model_validate(data)
        except ValidationError as exc:
            log(f"label refused action_id={action_id}: {exc.errors()[0].get('msg') if exc.errors() else exc}")
            return False, "label_invalid", {}
        self.rt._enqueue_outcome(out, f"-label-{uuid.uuid4().hex[:8]}")
        log(f"label queued action_id={action_id} label={label} by={out.label_by}")
        return True, None, {"action_id": action_id, "label": label, "label_by": out.label_by}

    def talk(self, req: PhysicalBodyOperatorRequestV1) -> Optional[Answer]:
        """Record the car mic and send the clip to Hub as Juniper's chat turn. The recording runs on its
        own thread and answers when the clip was sent (or why not). None: the answer comes later."""
        from app import talk_once
        from app.talk_client import HUB_WS_ENV, talk_enabled

        ls = self.window()
        if ls is None:
            return False, "no_window", {}
        if not talk_enabled():
            return False, "talk_disabled", {"set": "ORION_BODY_TALK_ENABLED=true"}
        if not os.environ.get(HUB_WS_ENV, "").strip():
            return False, "talk_no_hub_url", {"set": HUB_WS_ENV}
        if self._talk_sending:
            return False, "talk_busy", {}

        def answer(res: dict) -> None:
            # Runs on the talk thread, as soon as the clip is sent or has failed. The thread then listens for the
            # spoken reply, which can take many minutes. She can press Talk again now: that press has its own
            # thread and socket, and the replies wait for each other at the speaker.
            self._talk_sending = False
            self._reply(req, bool(res.get("sent")), None if res.get("sent") else str(res.get("reason") or "talk_failed"),
                        detail={k: v for k, v in res.items() if k != "reason"})

        def work() -> None:
            res = talk_once.talk(float(req.talk_seconds), ls.lease_id, on_result=answer, lease_live=lease_live)
            if res.get("sent"):
                log(f"talk ended request_id={req.request_id} lease={ls.lease_id} why={res.get('listen_ended')}")

        def lease_live() -> bool:
            now = self.window()
            return now is not None and now.lease_id == ls.lease_id

        self._talk = threading.Thread(target=work, name="car-talk", daemon=True)
        self._talk_sending = True
        try:
            self._talk.start()
        except RuntimeError as exc:    # no thread could be made
            self._talk_sending = False
            return False, "talk_failed", {"error": str(exc)}
        return None

    # -------------------------------------------------------------------- roam
    def start(self, *, lease_id: Optional[str], started_by: str, intent: str, why: Optional[str],
              max_seconds: Optional[int], correlation_id: str) -> Answer:
        rt, tr, now = self.rt, self.rt.tracker, self.rt.mono()
        if not self.cfg.enabled:
            return False, "roam_disabled", {}
        ls = rt.lease
        if ls is None or ls.status != "live":
            return False, "no_window", {}
        if not ls.is_window:
            # A lease armed at the car keeps every Phase 6 rule: one bounded move at a time.
            return False, "session_lease_no_roam", {}
        if ls.lease_id != lease_id:
            return False, "lease_mismatch", {}
        if now >= ls.expires_mono:
            return False, "window_expired", {}
        if self.run is not None:
            return False, "roam_running", {"roam_id": self.run.roam_id}
        if started_by == "orion" and ls.orion_hold:
            # Juniper stopped the last roam by hand (the remote or STOP). The next start is hers.
            return False, f"held_after_{ls.orion_hold}", {}
        if rt.pending is not None:
            return False, "busy", {}
        if not (tr.link_open and tr.link_ready and tr.hello is not None):
            return False, "link_not_ready", {}
        t, age = tr.telemetry, tr.telemetry_age(now)
        if t is None or age is None or age > TELEMETRY_FRESH_S:
            return False, "telemetry_stale", {}
        if t.mode == "estop" or t.estop == "latched":
            return False, "estop_latched", {}
        if t.mode == "rc" or (ls.last_rc_mono is not None and now - ls.last_rc_mono < TAKEOVER_WINDOW_S):
            return False, "rc_active", {}
        if t.fault:
            return False, "uno_fault", {}
        if not self._bus_ok(now) or not all(getattr(li, "connected", True) for li in rt.roam_listeners):
            return False, "bus_down", {}
        if self._fresh_nav() is None:
            return False, "camera_not_fresh", {}
        self._deaf_since = None
        if started_by != "orion":
            ls.orion_hold = None
        length = float(min(int(max_seconds or DEFAULT_ROAM_S), ROAM_MAX_SECONDS))
        wall = rt.wall()
        roam_id = f"roam-{uuid.uuid4().hex[:16]}"
        self.run = Run(roam_id=roam_id, lease_id=ls.lease_id, started_by=started_by, intent=intent.strip()[:280],
                       why=(why or "").strip()[:280] or None, correlation_id=correlation_id,
                       started_wall=wall, started_mono=now, ends_wall=wall + length, ends_mono=now + length,
                       uno_session=tr.hello.session, firmware=tr.hello.fw,
                       seg=Segment(seq_no=0, start_wall=wall, start_mono=now, last_mono=now))
        self.ended = None
        # The first stored event: what each pace word means in this roam, and which of them the car learned.
        p = self.paces(int(ls.speed_ceiling or ROAM_DEFAULT_CEILING))
        self.run.seg.events.append([0, "paces", {**{name: p.speed(name) for name in ROAM_PACE_ORDER},
                                                 "learned_floors": dict(self.floors), "firmware": tr.hello.fw}])
        try:
            rt.store.save_open_roam(self._open_record(self.run, 0, wall))
        except Exception as exc:  # noqa: BLE001 - the roam runs; only a restart during it would go unrecorded
            log(f"open roam NOT saved roam_id={roam_id}: {exc!r}")
        tr.active = ActiveCommand(ROAM_SOURCE, roam_id, started_by, correlation_id)
        if rt.retina is not None:
            rt.retina.take_shift()   # shift from before the start is not this roam's
        ls.last_activity_mono = now
        log(f"roam started roam_id={roam_id} by={started_by} lease={ls.lease_id} seconds={length:.0f} "
            f"ceiling={ls.speed_ceiling} intent={self.run.intent!r} correlation_id={correlation_id}")
        return True, None, {"roam_id": roam_id}

    def stop(self, roam_id: Optional[str], by: str) -> Answer:
        r = self.run
        # Juniper's stop ends whatever roam runs, whichever roam id her panel still shows.
        if r is None or (by != "juniper" and roam_id is not None and r.roam_id != roam_id):
            return False, "no_such_roam", {}
        self.end("stopped_by_orion" if by == "orion" else "stopped_by_juniper")
        return True, None, {"roam_id": r.roam_id}

    def end(self, reason: str, detail: Optional[str] = None) -> bool:
        """End the roam with one reason: stop line, last segment, a status with phase "ended". False
        when no roam runs. The first reason stands: a second call finds nothing to end."""
        r = self.run
        if r is None:
            return False
        self.run = None
        rt, now = self.rt, self.rt.mono()
        a = rt.tracker.active
        if a is not None and a.source == ROAM_SOURCE:
            rt.tracker.active = None
        if rt.tracker.link_open:
            rt._send(format_stop())
        ls = rt.lease
        if reason in HOLDS_ORION and ls is not None and ls.is_window and ls.status == "live":
            ls.orion_hold = reason
        self._account(r, now)
        r.seg.events.append([self._t_ms(r, now), "ended", detail or reason])
        r.left = r.right = 0
        self._flush(r, now, reason)
        self.ended = Ended(r, reason, now)
        log(f"roam ended roam_id={r.roam_id} reason={reason} detail={detail or '-'} lines={r.lines_sent} "
            f"segments={r.segments_stored} stuck={r.stuck_count} escapes={r.escapes}")
        try:
            self.publish_status()
        except Exception as exc:  # noqa: BLE001 - the stop line is out and the roam is over; a status line is not worth a raise
            log(f"roam ended status NOT published roam_id={r.roam_id}: {exc!r}")
        return True

    # ------------------------------------------------------------- serial facts
    def on_telemetry(self, t: Telemetry) -> None:
        if self.run is None:
            return
        if t.mode == "rc":
            self.end("rc_takeover")       # the sticks won in the firmware; the roam never resumes by itself
        elif t.mode == "estop":
            self.end("estop")
        elif t.fault:
            self.end("fault", detail=f"uno_fault:{t.fault}")

    def on_senses(self, s: Senses) -> None:
        """One reading of the car's own sensors. The distance goes to the reflex (_range). The whole reading is kept
        with the running segment; no driving rule reads the rest of it. Readings past the row cap are left out and
        counted (at 15 a second a segment fills half of it)."""
        self._ranges.append((self.rt.mono(), s.dist_cm))
        r = self.run
        if r is None:
            return
        near = range_free(s.dist_cm)
        if near is not None and near < STOP_LINE and r.left > 0 and r.right > 0:
            r.last_tick = -1e9   # driving at a near thing: decide on the next loop, not up to TICK_S later
        if len(r.seg.senses) >= ROAM_SENSE_TRACE_MAX_ROWS:
            r.seg.senses_cut += 1
            return
        acc, gyr = s.acc_mg or (None,) * 3, s.gyr_dps or (None,) * 3
        row = dict(t_ms=self._t_ms(r, self.rt.mono()), dist_cm=s.dist_cm,
                   line_left=s.line[0], line_middle=s.line[1], line_right=s.line[2],
                   acc_x_mg=acc[0], acc_y_mg=acc[1], acc_z_mg=acc[2],
                   turn_x_dps=gyr[0], turn_y_dps=gyr[1], turn_z_dps=gyr[2], volt_raw=s.volt_raw)
        r.seg.senses.append([row[name] for name in ROAM_SENSE_COLUMNS])

    def on_damaged_senses(self) -> None:
        if self.run is not None:
            self.run.seg.senses_bad += 1

    def _note_trouble(self, r: Run, now: float, drive: Drive, shift_px: Optional[float]) -> None:
        """Remember which decision was in force when the car's trouble (a still view, or turning in place) began, for
        the escape that may follow 1.5 to 5 s later: a new decision can fall in between. What this tick sees happened
        under the decision of the tick before. A hold or an escape does not end trouble: only a turn that opened the
        floor does, or the car seen moving. r.phase is still the phase of the tick before."""
        if any(word == "escape" for word, _ in drive.events):
            blamed = r.trouble_decision_id if r.in_trouble else r.tick_decision_id
            # Stored for every escape, also with no decision to blame (null: the car was on its own reflex).
            r.seg.events.append([self._t_ms(r, now), "stuck_choice", blamed])
            if blamed is not None:
                r.stuck_decision_ids = [d for d in r.stuck_decision_ids if d != blamed][-9:] + [blamed]
            r.in_trouble, r.trouble_decision_id, r.turning = True, blamed, False
        elif drive.phase in ("cruising", "avoiding"):
            if r.reflex.still_since is not None or r.reflex.avoid_since is not None or drive.learned is not None:
                if not r.in_trouble:
                    r.in_trouble, r.trouble_decision_id = True, r.tick_decision_id
                r.turning = drive.phase == "avoiding"
            elif r.turning or (r.phase == "cruising" and shift_px is not None and shift_px >= STALL_SHIFT_PX):
                r.in_trouble = r.turning = False
        r.tick_decision_id = r.steer.decision_id if r.steer is not None else None

    def on_ack(self, p: MotorAck) -> bool:
        r = self.run
        if r is None or p.seq not in r.unacked:
            return False
        sent = r.unacked[p.seq]
        for seq in [s for s in r.unacked if s <= p.seq]:
            del r.unacked[seq]
        self.rt.tracker.last_ack_rtt_ms = round((self.rt.mono() - sent) * 1000, 1)
        return True

    def on_nak(self, p: MotorNak) -> bool:
        r = self.run
        if r is None or p.seq not in r.unacked:
            return False
        reason = {"estop": "estop", "session": "uno_session_changed", "no_session": "uno_session_changed"}.get(
            p.reason, "fault")
        self.end(reason, detail=f"uno_nak:{p.reason}")
        return True

    # -------------------------------------------------------------------- loop
    def tick(self) -> None:
        """Once per Runtime.step: requests first (a stop is never behind a motor line), then the roam."""
        for kind, raw in self.inbox.take():
            try:
                if kind == "operator":
                    self.handle_operator(raw)
                else:
                    self.handle_roam_request(raw)
            except Exception as exc:  # noqa: BLE001 - one bad bus message must not leave step()
                self.requests_bad += 1
                log(f"roam request dropped: handling raised {type(exc).__name__}: {exc} (bad so far {self.requests_bad})")
                if _peek_op(raw) in ("stop", "close_window"):
                    self._force_stop("stop_request_raised")   # a stop that could not be handled still stops
        for kind, raw in self.inbox.take_cancelled():
            try:
                self._refuse_cancelled(kind, raw)
            except Exception as exc:  # noqa: BLE001
                log(f"cancelled request not answered: {type(exc).__name__}: {exc}")
        r = self.run
        if r is not None:
            self._tick_run(r)
        now = self.rt.mono()
        has_window = self.window() is not None
        pd = self.rt.pending
        move = None if pd is None else pd.req.action_id
        moved, self._shown_move = move != self._shown_move, move
        # A jog or single move that began or ended is a change in what the motors are told: say it at once.
        if has_window and (moved or now - self._last_status >= STATUS_EVERY_S):
            self.publish_status()
        elif self._had_window and not has_window:
            self.publish_status()         # one last line: the window is gone
        self._had_window = has_window

    def _tick_run(self, r: Run) -> None:
        rt, tr, now = self.rt, self.rt.tracker, self.rt.mono()
        ls = rt.lease
        if ls is None or ls.status != "live" or ls.lease_id != r.lease_id:
            self.end("window_closed", detail="lease_gone")
            return
        if not tr.link_open:
            self.end("link_lost")
            return
        if not tr.link_ready or tr.hello is None or tr.hello.session != r.uno_session:
            self.end("uno_session_changed")
            return
        age = tr.telemetry_age(now)
        if age is None or age > LINK_SILENT_S:
            self.end("link_lost", detail="telemetry_silent")
            return
        if now >= ls.expires_mono:
            # Runtime._session_housekeeping ends the window first. This is the second lock on the same door.
            rt.end_session("expired")
            self.end("window_expired")   # nothing to end when end_session did it
            return
        if now >= r.ends_mono:
            self.end("time_up")
            return
        if not self._bus_ok(now):
            self.end("bus_lost")
            return
        if not self._listening(now):
            self.end("bus_lost", detail="request_listener_down")
            return
        if r.unacked and now - min(r.unacked.values()) > ACK_LOST_S:
            self.end("fault", detail="no_ack_from_uno")
            return
        if now - r.last_tick < TICK_S - 0.01:
            return
        r.last_tick = now
        changed = False
        nav = self._fresh_nav()
        if nav is None:
            if r.blind_since is None:
                r.blind_since = now
            if now - r.blind_since >= BLIND_END_S:
                self.end("camera_blind")
                return
        else:
            r.blind_since = None
        if r.steer is not None and now >= r.steer.expires_mono:
            r.seg.events.append([self._t_ms(r, now), "steer_expired", r.steer.decision_id])
            r.steer = None
            changed = True   # the panel shows the steer in force: say at once that it is gone
        close_up = nav is not None and nav.get("close_up") is True
        if close_up and not r.close_up:
            r.seg.events.append([self._t_ms(r, now), "close_up", None])
        r.close_up = close_up
        range_cm, eyes_lost = self._range(now)
        if eyes_lost != bool(r.eyes_lost):
            r.seg.events.append([self._t_ms(r, now), "eyes", "lost" if eyes_lost else "back"])
        r.eyes_lost = eyes_lost
        if not eyes_lost:
            r.eyes_answered, r.eyes_lost_since = True, None
        elif r.eyes_lost_since is None:
            r.eyes_lost_since = now
        elif r.eyes_answered and now - r.eyes_lost_since >= EYES_END_S:
            self.end("eyes_lost")
            return
        peak, total = rt.retina.take_shift() if rt.retina is not None else (None, 0.0)
        seen = Seen(now=now, free=None if nav is None else tuple(nav["free"]), shift_px=peak,
                    bias=r.steer.bias if r.steer else 0.0, pace=r.steer.pace if r.steer else "cruise",
                    last_left=r.left, last_right=r.right, range_cm=range_cm, eyes_lost=eyes_lost)
        ceiling = int(ls.speed_ceiling or ROAM_DEFAULT_CEILING)
        self._prove_learning(r, peak)
        r.reflex, drive = reflex(r.reflex, seen, self.paces(ceiling))
        self._note_trouble(r, now, drive, peak)
        self._account(r, now)
        for word, detail in drive.events:
            r.seg.events.append([self._t_ms(r, now), word, detail])
            if word == "stuck":
                r.stuck_count += 1
                r.seg.stuck_count += 1
            elif word == "escape":
                r.escapes += 1
                r.seg.escapes += 1
        if drive.learned is not None:
            near = range_free(range_cm)
            r.trial_pinned = close_up or (near is not None and near < STOP_LINE)
            self._learn(r, *drive.learned, ceiling)
        changed = changed or drive.phase != r.phase
        r.phase = drive.phase
        if drive.end is not None:
            self.end(drive.end)
            return
        # The stuck rule needs a measured camera shift. Motors on and none measured (blur, a weak
        # match) for UNMEASURED_END_S: nothing can tell a moving car from one pushing a wall.
        if peak is not None or not (r.left or r.right):
            r.unmeasured_since = None
        elif r.unmeasured_since is None:
            r.unmeasured_since = now
        elif now - r.unmeasured_since >= UNMEASURED_END_S:
            self.end("camera_blind", detail="shift_unmeasured")
            return
        self._drive(r, drive.left, drive.right, now)
        if self.run is not r:
            return   # the write failed: the link is lost and the roam already ended
        r.seg.shift_total += total
        r.seg.trace.append([
            self._t_ms(r, now), r.left, r.right,
            -1 if nav is None else int(round(min(nav["free"][3:6]) * 100)),   # -1: no fresh frame
            -1 if peak is None else int(round(peak * 10)),                    # -1: shift not measured
            PHASE_CODE[r.phase],
        ])
        if changed:
            self.publish_status()
        if now - r.seg.start_mono >= SEGMENT_MAX_S or len(r.seg.trace) >= ROAM_TRACE_MAX_SAMPLES:
            self._flush(r, now, None)
            r.seg = Segment(seq_no=r.seg.seq_no + 1, start_wall=rt.wall(), start_mono=now, last_mono=now)

    def _t_ms(self, r: Run, now: float) -> int:
        return int(round((now - r.seg.start_mono) * 1000))

    def _account(self, r: Run, now: float) -> None:
        """Add the time since the last tick to the segment's motors-on time."""
        if r.motors_on:
            r.seg.on_s += max(0.0, now - r.seg.last_mono)
        r.seg.last_mono = now

    def _drive(self, r: Run, left: int, right: int, now: float) -> None:
        rt = self.rt
        cap = min(int(rt.lease.speed_ceiling or ROAM_DEFAULT_CEILING), rt.speed_cap())
        left, right = max(-cap, min(cap, int(left))), max(-cap, min(cap, int(right)))
        r.left, r.right = left, right
        if left == 0 and right == 0:
            if r.motors_on:
                r.motors_on = False
                r.unacked.clear()
                rt._send(format_stop())
            return
        seq = rt.next_seq
        rt.next_seq += 1
        r.unacked[seq] = now
        r.motors_on = True
        r.lines_sent += 1
        # No stop between two lines: the new line replaces the old one in the firmware.
        rt._send(format_motor_v2(r.uno_session, seq, f"r{seq}"[-16:], left, right, MOTOR_TTL_MS,
                                 max_speed=rt.speed_cap()))

    def _learn(self, r: Run, pace: str, speed: int, ceiling: int) -> None:
        """A speed showed no camera shift. That pace and every slower pace are tried at least at the
        new speed for the rest of this roam. Nothing is stored yet: a car held off the floor, or
        pinned against a thing, shows no shift at any speed (_prove_learning stores it)."""
        lim = learn_limits(self.floors)
        for name in ROAM_PACE_ORDER:
            # Each pace keeps its own limit: two steps above what is stored for it, under the ceiling.
            want = min(int(speed), int(ceiling), lim[name])
            if max(ROAM_PACE_SPEEDS[name], self.floors.get(name, 0), r.trial.get(name, 0)) < want:
                r.trial[name] = want
            if name == pace:
                break
        r.moving_ticks = 0
        log(f"roam trying pace={pace} floor={speed} trial={r.trial} stored={self.floors}")

    def _prove_learning(self, r: Run, shift_px: Optional[float]) -> None:
        """Store a raised floor once the camera saw the car move at it for LEARN_KEEP_TICKS ticks running.
        Kept in the SQLite store, so the next roam starts from it. A roam that ends first stores nothing."""
        if not r.trial or shift_px is None:
            return   # a shift that was not measured is no evidence either way
        if r.trial_pinned:
            return   # the thing at the nose held the car, not a low speed: good for this roam only
        told = max(abs(r.left), abs(r.right))
        if shift_px < STALL_SHIFT_PX or told < min(r.trial.values()):
            r.moving_ticks = 0
            return
        r.moving_ticks += 1
        if r.moving_ticks < LEARN_KEEP_TICKS:
            return
        r.moving_ticks = 0
        for name in [p for p, v in r.trial.items() if v <= told]:
            speed = r.trial.pop(name)
            if speed > max(ROAM_PACE_SPEEDS[name], self.floors.get(name, 0)):
                self.floors[name] = speed
                self.rt.store.save_roam_floor(name, speed)
        log(f"roam learned: the car moves at {told}; floors stored={self.floors}")

    def forget_learning(self, pace: Optional[str] = None) -> Answer:
        """Forget one pace's learned speed, or all of them."""
        if pace is not None and pace not in ROAM_PACE_SPEEDS:
            return False, "unknown_pace", {}
        n = self.rt.store.clear_roam_floors(pace)
        if pace is None:
            self.floors = {}
        else:
            self.floors.pop(pace, None)
        if self.run is not None:
            if pace is None:
                self.run.trial.clear()
            else:
                self.run.trial.pop(pace, None)
        log(f"roam learning forgotten pace={pace or 'all'} ({n} pace floors cleared)")
        return True, None, {"cleared": n}

    def _flush(self, r: Run, now: float, ended_reason: Optional[str]) -> None:
        """Queue the current segment in the durable outbox. One row, one Postgres ack."""
        seg, rt = r.seg, self.rt
        dur = max(0.0, now - seg.start_mono)
        segment_id = f"{r.roam_id}-{seg.seq_no:04d}"
        # On every segment, so an empty sense_trace explains itself: old firmware, or a line that never came.
        about_senses = [self._t_ms(r, now), "senses", {"firmware": r.firmware, "kept": len(seg.senses),
                                                       "cut": seg.senses_cut, "damaged": seg.senses_bad}]
        events = seg.events[:199]
        events.insert(len(events) - (1 if events and events[-1][1] == "ended" else 0), about_senses)   # "ended" stays last
        try:
            row = PhysicalBodyRoamSegmentV1(
                segment_id=segment_id, roam_id=r.roam_id, lease_id=r.lease_id, seq_no=seg.seq_no,
                started_by=r.started_by, intent=r.intent, why=r.why, correlation_id=r.correlation_id,
                started_at=_ts(seg.start_wall), ended_at=_ts(seg.start_wall + dur), uno_session=r.uno_session,
                speed_ceiling=self._ceiling(),
                trace=seg.trace[:ROAM_TRACE_MAX_SAMPLES], sense_trace=seg.senses,
                events=events,
                driven_share=round(min(1.0, seg.on_s / dur), 3) if dur > 0 else 0.0,
                shift_px_total=round(seg.shift_total, 2), stuck_count=seg.stuck_count, escapes=seg.escapes,
                decision_ids=list(seg.decision_ids), roam_ended_reason=ended_reason)
            event_id = f"pbr-{segment_id}"
            # The last segment clears the open roam record; any other moves it to the next segment.
            rt.store.enqueue_segment(
                event_id, ROAM_SEGMENT_CHANNEL,
                envelope_json(row, event_id=event_id, node=rt.tracker.node, correlation_id=r.correlation_id),
                needs_ack=rt.require_ack, now=rt.wall(),
                open_roam=None if ended_reason is not None
                else self._open_record(r, seg.seq_no + 1, seg.start_wall + dur))
            r.segments_stored += 1
        except Exception as exc:  # noqa: BLE001 - the roam ends either way; say the row is missing
            log(f"roam segment NOT queued segment_id={segment_id} reason={ended_reason}: {exc!r}")
            if ended_reason is not None:
                # The roam did end, for another reason than a restart. The next start must not say otherwise.
                try:
                    rt.store.save_open_roam(None)
                except Exception as exc2:  # noqa: BLE001
                    log(f"open roam NOT cleared roam_id={r.roam_id}: {exc2!r}")

    # ---------------------------------------------------- a roam cut by a restart
    def _ceiling(self) -> int:
        ls = self.rt.lease
        return int(ls.speed_ceiling or ROAM_DEFAULT_CEILING) if ls is not None else ROAM_DEFAULT_CEILING

    def _open_record(self, r: Run, seq_no: int, segment_start_wall: float) -> str:
        """Just enough to close this roam after a crash. seq_no and the time name the segment that is not
        stored yet. An intent set in the middle of a segment is kept from the next segment on."""
        return json.dumps(dict(
            roam_id=r.roam_id, lease_id=r.lease_id, seq_no=seq_no, started_by=r.started_by, intent=r.intent,
            why=r.why, correlation_id=r.correlation_id, uno_session=r.uno_session,
            speed_ceiling=self._ceiling(), segment_start_wall=segment_start_wall))

    def close_cut_roam(self) -> None:
        """Called once at start. The process before this one died in the middle of a roam (a clean stop
        ends the roam itself), so its last segment was never written. Queue one that says so: nothing in it
        is claimed about what the car did after the last stored moment. Queued and cleared in one
        transaction, and its id is the id the lost segment would have had, so it can go out only once. A power cut can
        lose the store's last writes (synchronous=NORMAL); this covers a process that died, not that."""
        rt = self.rt
        try:
            raw = rt.store.open_roam()
            if raw is None:
                return
            try:
                rec = json.loads(raw)
                last_known = _ts(float(rec.pop("segment_start_wall")))
                segment_id = f"{rec['roam_id']}-{int(rec['seq_no']):04d}"
                row = PhysicalBodyRoamSegmentV1(
                    segment_id=segment_id, started_at=last_known, ended_at=last_known, trace=[],
                    events=[[0, "end_not_observed", f"the runtime restarted during the roam; last known "
                             f"{last_known.isoformat()}, noticed {_ts(rt.wall()).isoformat()}"]],
                    driven_share=0.0, shift_px_total=0.0, roam_ended_reason="runtime_restart", **rec)
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError) as exc:
                log(f"open roam record unreadable, dropped: {exc!r}")
                rt.store.save_open_roam(None)
                return
            event_id = f"pbr-{segment_id}"
            new = rt.store.enqueue_segment(
                event_id, ROAM_SEGMENT_CHANNEL,
                envelope_json(row, event_id=event_id, node=rt.tracker.node, correlation_id=row.correlation_id),
                needs_ack=rt.require_ack, now=rt.wall(), open_roam=None)
            log(f"roam cut by a restart closed roam_id={row.roam_id} segment_id={segment_id} queued={new}")
        except Exception as exc:  # noqa: BLE001 - the daemon must start; the record stays for the next start
            log(f"roam cut by a restart NOT closed: {exc!r}")

    # ------------------------------------------------------------------ status
    def status(self, *, request_id: Optional[str] = None, accepted: Optional[bool] = None,
               refuse_reason: Optional[str] = None) -> PhysicalBodyRoamStatusV1:
        rt, now = self.rt, self.rt.mono()
        ls, r, e = self.window(), self.run, self.ended
        raw, fresh = self._nav_raw(), self._fresh_nav()
        data: dict[str, Any] = dict(
            event_id=f"pbrs-{uuid.uuid4().hex}", observed_at=_ts(rt.wall()), phase="idle",
            lease_id=ls.lease_id if ls else None,
            window_expires_at=_ts(ls.expires_wall) if ls else None,
            speed_ceiling=ls.speed_ceiling if ls else None,
            free=None if fresh is None else [round(float(x), 3) for x in fresh["free"]],
            frame_age_ms=None if raw is None else int(max(0.0, rt.wall() - float(raw["ts"])) * 1000),
            shift_px=None if fresh is None else fresh.get("shift_px"),
            request_id=request_id, accepted=accepted, refuse_reason=refuse_reason)
        shown = r if r is not None else (e.run if e is not None and now - e.at_mono <= ENDED_SHOW_S else None)
        if shown is not None:
            data.update(roam_id=shown.roam_id, started_by=shown.started_by, intent=shown.intent,
                        started_at=_ts(shown.started_wall), ends_at=_ts(shown.ends_wall),
                        stuck_count=shown.stuck_count, escapes=shown.escapes,
                        stuck_decision_ids=list(shown.stuck_decision_ids),
                        segments_stored=shown.segments_stored)
        if r is not None:
            data.update(phase=r.phase, left=r.left, right=r.right)
            if r.steer is not None:
                data["steer"] = PhysicalBodyRoamSteerV1(
                    bias=r.steer.bias, pace=r.steer.pace, received_at=_ts(r.steer.received_wall),
                    expires_at=_ts(r.steer.expires_wall), decision_id=r.steer.decision_id)
        elif shown is not None:
            data.update(phase="ended", ended_reason=e.reason)
        if r is None and rt.pending is not None:
            # No roam, but a jog or a single move is in flight: the motors were told its speeds.
            data.update(left=rt.pending.req.left, right=rt.pending.req.right)
        return PhysicalBodyRoamStatusV1(**data)

    def publish_status(self, *, correlation_id: Optional[str] = None, **answer: Any) -> PhysicalBodyRoamStatusV1:
        """One status line, straight to the bus (never the durable outbox). Dropped when the bus is down."""
        st = self.status(**answer)
        self._last_status = self.rt.mono()
        self.out.put(ROAM_STATUS_CHANNEL, envelope_json(st, event_id=st.event_id, node=self.rt.tracker.node,
                                                        correlation_id=correlation_id))
        return st

    def _reply(self, req_or_id: Any, ok: bool, reason: Optional[str], *, op: Optional[str] = None,
               detail: Optional[dict] = None) -> PhysicalBodyOperatorReplyV1:
        request_id = req_or_id if isinstance(req_or_id, str) else req_or_id.request_id
        op = op or req_or_id.op
        detail = dict(detail or {})
        rep = PhysicalBodyOperatorReplyV1(
            request_id=request_id, op=op, ok=ok, reason=reason, lease_id=detail.pop("lease_id", None),
            action_id=detail.pop("action_id", None), detail=detail, replied_at=_ts(self.rt.wall()))
        self.out.put(OPERATOR_REPLY_CHANNEL, envelope_json(rep, event_id=f"pbor-{request_id}",
                                                           node=self.rt.tracker.node, correlation_id=None))
        if not ok:
            log(f"operator {op} refused request_id={request_id} reason={reason}")
        return rep

    # ---------------------------------------------------------------- requests
    def _refuse_cancelled(self, kind: str, raw: object) -> None:
        """Answer a request to start motion that was still waiting when a stop arrived."""
        payload, corr = decode_action_request(raw)
        rid = payload.get("request_id") if payload else None
        if not (isinstance(rid, str) and rid.strip() and len(rid) <= 200):
            return
        log(f"{kind} request refused request_id={rid} reason={STOPPED_FIRST}")
        if kind == "operator":
            if payload.get("op") in get_args(OperatorOp):
                self._reply(rid, False, STOPPED_FIRST, op=payload["op"])
        else:
            self.publish_status(correlation_id=corr, request_id=rid, accepted=False, refuse_reason=STOPPED_FIRST)

    def _stale(self, requested_at, limit_s: float = REQUEST_MAX_AGE_S) -> bool:
        return abs(self.rt.wall() - _utc(requested_at).timestamp()) > limit_s

    def handle_operator(self, raw: object) -> Optional[PhysicalBodyOperatorReplyV1]:
        """One PhysicalBodyOperatorRequestV1, on the control loop. Returns the reply it published, or
        None when nothing could be answered (unreadable) or the answer comes later (talk)."""
        payload, _corr = decode_action_request(raw)
        if payload is None:
            log("operator request ignored: not a JSON envelope with an object payload")
            return None
        try:
            req = PhysicalBodyOperatorRequestV1.model_validate(payload)
        except ValidationError as exc:
            rid, op = payload.get("request_id"), payload.get("op")
            if op in ("stop", "close_window"):
                self._force_stop("stop_request_invalid")
            first = exc.errors()[0] if exc.errors() else {}
            what = f"{'.'.join(str(p) for p in first.get('loc', ()))}: {first.get('type', 'invalid')}"
            if isinstance(rid, str) and rid.strip() and len(rid) <= 200 and op in get_args(OperatorOp):
                return self._reply(rid, False, "request_invalid", op=op, detail={"error": what})
            log(f"operator request invalid and cannot be answered; dropped ({what})")
            return None
        if req.body_id != BODY_ID:
            return self._reply(req, False, "request_invalid", detail={"error": "body_id"})
        # A late copy of a request that can start motion is refused. A stop is never too late.
        if req.op in ("open_window", "jog", "talk") and self._stale(req.requested_at):
            return self._reply(req, False, "request_stale")
        if req.op == "open_window":
            ok, why, detail = self.open_window(req.who, req.minutes, req.speed_ceiling)
        elif req.op == "close_window":
            ok, why, detail = self.close_window()
        elif req.op == "stop":
            ok, why, detail = self.stop_now()
        elif req.op == "jog":
            ok, why, detail = self.jog(req.who, req.left, req.right, req.duration_ms)
        elif req.op == "label":
            ok, why, detail = self.label(req.action_id, req.label, req.who, req.requested_at)
        else:
            ans = self.talk(req)
            if ans is None:
                return None
            ok, why, detail = ans
        return self._reply(req, ok, why, detail=detail)

    def handle_roam_request(self, raw: object) -> Optional[PhysicalBodyRoamStatusV1]:
        """One PhysicalBodyRoamRequestV1, on the control loop. The answer is a status with the request's
        id, accepted and (when refused) the reason."""
        payload, _corr = decode_action_request(raw)
        if payload is None:
            log("roam request ignored: not a JSON envelope with an object payload")
            return None
        try:
            req = PhysicalBodyRoamRequestV1.model_validate(payload)
        except ValidationError as exc:
            rid = payload.get("request_id")
            if payload.get("op") == "stop":
                self._force_stop("stop_request_invalid")
            first = exc.errors()[0] if exc.errors() else {}
            log(f"roam request invalid ({'.'.join(str(p) for p in first.get('loc', ()))}: "
                f"{first.get('type', 'invalid')})")
            if isinstance(rid, str) and rid.strip() and len(rid) <= 200:
                return self.publish_status(request_id=rid, accepted=False, refuse_reason="request_invalid")
            return None
        ok, why = True, None
        if req.body_id != BODY_ID:
            ok, why = False, "request_invalid"
        elif req.op == "start":
            if self._stale(req.requested_at):
                ok, why = False, "request_stale"
            else:
                ok, why, _d = self.start(lease_id=req.lease_id, started_by="orion" if req.chooser == "orion" else "juniper",
                                         intent=req.intent or "", why=req.why, max_seconds=req.max_seconds,
                                         correlation_id=req.correlation_id)
        elif req.op == "stop":
            ok, why, _d = self.stop(req.roam_id, req.chooser)
        else:
            r, now = self.run, self.rt.mono()
            if r is None or r.roam_id != req.roam_id:
                ok, why = False, "no_such_roam"
            elif req.op == "set_intent":
                r.intent = (req.intent or "").strip()[:280]
                r.seg.events.append([self._t_ms(r, now), "intent", r.intent])
                log(f"roam intent set roam_id={r.roam_id} by={req.chooser} intent={r.intent!r}")
            elif self._stale(req.requested_at, STEER_MAX_AGE_S):
                ok, why = False, "request_stale"  # held up on the bus: the steer in force stays as it is
                # Stored, so "the planner steers and the car does not listen" (late, or the clocks disagree) can
                # be read later. The number is how old the steer was by the Pi's clock; below 0: the clocks.
                r.seg.events.append([self._t_ms(r, now), "steer_refused",
                                     round(self.rt.wall() - _utc(req.requested_at).timestamp(), 1)])
            else:  # steer: the newest replaces the one in force
                wall = self.rt.wall()
                r.steer = Steer(bias=float(req.bias), pace=str(req.pace), received_wall=wall,
                                expires_wall=wall + float(req.steer_ttl_s),
                                expires_mono=now + float(req.steer_ttl_s), decision_id=req.decision_id)
                r.seg.events.append([self._t_ms(r, now), "steer_applied", [round(r.steer.bias, 3), r.steer.pace]])
                if req.decision_id and req.decision_id not in r.seg.decision_ids:
                    r.seg.decision_ids.append(req.decision_id)
        if not ok:
            log(f"roam {req.op} refused request_id={req.request_id} chooser={req.chooser} reason={why}")
        return self.publish_status(correlation_id=req.correlation_id, request_id=req.request_id, accepted=ok,
                                   refuse_reason=why)

    # --------------------------------------------------------- control socket
    def control(self, msg: dict) -> dict:
        """Control-socket op "roam" (app.cli on the Pi): the same calls the bus requests make."""
        do = msg.get("do")
        who = msg.get("who") or "unknown"
        if do == "status":
            ls = self.window()
            p = self.paces(int(ls.speed_ceiling) if ls and ls.speed_ceiling else ROAM_DEFAULT_CEILING)
            link = self.rt.retina
            return {"status": "ok", "roam_enabled": self.cfg.enabled, "speed_cap": self.rt.speed_cap(),
                    "roam": self.status().model_dump(mode="json"),
                    "paces": {name: p.speed(name) for name in ROAM_PACE_ORDER}, "learned_floors": dict(self.floors),
                    "nav": self._nav_raw(), "nav_error": None if link is None else link.last_nav_error,
                    "inbox_dropped": self.inbox.dropped, "status_lines_failed": self.out.failed}
        if do == "window_open":
            minutes, ceiling = msg.get("minutes"), msg.get("speed_ceiling")
            if isinstance(ceiling, bool) or (ceiling is not None and not isinstance(ceiling, int)):
                return {"status": "rejected", "reason": "bad_request"}
            ok, why, detail = self.open_window(who, minutes, ceiling)
        elif do == "window_close":
            ok, why, detail = self.close_window()
        elif do == "start":
            intent, reason = msg.get("intent"), msg.get("why")
            seconds = msg.get("max_seconds")
            if not (isinstance(intent, str) and intent.strip() and isinstance(reason, str) and reason.strip()) \
                    or isinstance(seconds, bool) or (seconds is not None and not isinstance(seconds, int)):
                return {"status": "rejected", "reason": "bad_request"}
            ls = self.window()
            ok, why, detail = self.start(lease_id=ls.lease_id if ls else None, started_by="juniper", intent=intent,
                                         why=reason, max_seconds=seconds, correlation_id=str(uuid.uuid4()))
        elif do == "stop":
            ok, why, detail = self.stop_now()
        elif do == "forget":
            pace = msg.get("pace")
            if pace is not None and not isinstance(pace, str):
                return {"status": "rejected", "reason": "bad_request"}
            ok, why, detail = self.forget_learning(pace)
        else:
            return {"status": "rejected", "reason": "unknown_op"}
        return dict(detail, status="ok") if ok else dict(detail, status="rejected", reason=why)
