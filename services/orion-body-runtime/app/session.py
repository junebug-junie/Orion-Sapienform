"""Phase 6 session lease and RC demonstrations: the facts, not the wiring.

Spec: docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md
sections 6.1 (lease), 6.3 (admission) and 6.4 (demonstrations). app/runtime.py
owns the control loop and calls into this module; nothing here touches the
serial port, the bus or the store.

A lease is minted on the Pi when Juniper arms a session at the car. It moves
pending_rc_proof -> live -> ended and never back. Orion may ask for a move only
while it is live.
"""

from __future__ import annotations

import math
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Mapping, Optional

from orion.schemas.physical_body import APPLIED_TRACE_MAX_SAMPLES, PhysicalBodyOrionSessionV1
from orion.schemas.physical_body_roam import ROAM_WINDOW_LEASE_PREFIX

# The lease goes live only when the RC proof (a mode=rc line, then a rest line) lands this soon after arm.
RC_PROOF_WINDOW_S = 60.0
# An Orion request is refused too_soon this long after an Orion move ended or the last mode=rc line.
MIN_GAP_S = 3.0
# In a roam window the gap after an Orion move is this short. The gap after a mode=rc line stays MIN_GAP_S.
WINDOW_MIN_GAP_S = 1.0
# A window's budget is its time, not a move count. The lease shape still needs a number.
WINDOW_MOVES_MAX = 1_000_000
# RC that starts while an Orion move is in flight, or this soon after one ended, is a takeover: the session ends.
# It must stay longer than Retina's after-frame wait (AFTER_DELAY_S + AFTER_WAIT_S), so an Orion move's after
# frame is never taken during an RC drive that does not count as a takeover (tests/test_contract_pins.py).
TAKEOVER_WINDOW_S = 3.0
# requested_at further than this from the Pi clock (either way) is refused request_stale.
REQUEST_MAX_AGE_S = 5.0
# One demonstration keeps at most this much trace; the rest is cut and the row says trace_truncated.
DEMO_TRACE_CAP_S = 30.0
# A demonstration whose telemetry stops arriving (port still open) is closed as failed after this long.
DEMO_QUIET_S = 2.0
RC_DEMO_REASON = "rc_demonstration"
# A label set with --label and not used by a drive or nudge within this long is dropped (and logged). So a
# label typed and then forgotten cannot land on a much later stick move. A dropped label is the safe side:
# an unlabeled row never enters the calibration fit (Orion's review of PR #4941, round 2; issue #4946).
LABEL_TTL_S = 120.0

DEFAULT_MINUTES = 15
DEFAULT_MOVES = 10
IDLE_S_CAP = 600.0

ENDED_BY_OPERATOR = "ended_by_operator"
# Every word a lease can end with (seam 5 of the Phase 6 build). trouble:<status> is an Orion move that failed.
ENDED_REASONS: frozenset[str] = frozenset({
    ENDED_BY_OPERATOR, "expired", "moves_used", "idle", "rc_takeover", "estop", "link_lost",
    "uno_session_changed", "runtime_restart", "rc_proof_missing", "trouble:failed", "trouble:timeout",
    # A roam window closed from the Hub panel or the Pi CLI (free roam spec 2026-12-25).
    "window_closed",
})
WINDOW_CLOSED = "window_closed"

_WHO_RE = re.compile(r"[^A-Za-z0-9_.-]")


def clean_who(who: object) -> str:
    """The operator name as it goes into the lease id. Self-declared, never verified (issue #4511)."""
    text = _WHO_RE.sub("_", str(who or "").strip())[:40]
    return text or "unknown"


def _ts(wall: float) -> datetime:
    return datetime.fromtimestamp(wall, tz=timezone.utc)


def _flag(raw: Optional[str], default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _number(env: Mapping[str, str], key: str, default: float, log: Callable[[str], None]) -> float:
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        log(f"{key}={raw!r} is not a number; using {default:g}")
        return default
    if not math.isfinite(val) or not val > 0:
        log(f"{key}={raw!r} must be a finite number above 0; using {default:g}")
        return default
    return val


def _whole(env: Mapping[str, str], key: str, default: int, log: Callable[[str], None]) -> int:
    """A whole-number limit of at least 1. 0.5 would round to 0 and refuse every arm with no word why."""
    val = _number(env, key, default, log)
    if val < 1:
        log(f"{key}={val:g} must be at least 1; using {default:g}")
        return default
    return int(val)


@dataclass(frozen=True)
class SessionConfig:
    """Operator limits, from env (services/orion-body-runtime/.env_example)."""

    enabled: bool = True            # ORION_BODY_ORION_COMMAND_ENABLED: 0 refuses the arm op
    max_minutes: int = 30           # ORION_BODY_SESSION_MAX_MIN
    max_moves: int = 20             # ORION_BODY_SESSION_MAX_MOVES
    idle_s: float = 600.0           # ORION_BODY_SESSION_IDLE_S (capped at IDLE_S_CAP)
    rc_fresh_s: float = 600.0       # ORION_BODY_RC_FRESH_S

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None,
                 log: Callable[[str], None] = print) -> "SessionConfig":
        e = os.environ if env is None else env
        idle = _number(e, "ORION_BODY_SESSION_IDLE_S", 600.0, log)
        if idle > IDLE_S_CAP:
            log(f"ORION_BODY_SESSION_IDLE_S={idle:g} is above the cap; using {IDLE_S_CAP:g}")
            idle = IDLE_S_CAP
        return cls(
            enabled=_flag(e.get("ORION_BODY_ORION_COMMAND_ENABLED"), True),
            max_minutes=_whole(e, "ORION_BODY_SESSION_MAX_MIN", 30, log),
            max_moves=_whole(e, "ORION_BODY_SESSION_MAX_MOVES", 20, log),
            idle_s=idle,
            rc_fresh_s=_number(e, "ORION_BODY_RC_FRESH_S", 600.0, log),
        )


@dataclass
class Lease:
    lease_id: str
    who: str
    status: str                      # pending_rc_proof | live | ended
    armed_wall: float
    expires_wall: float
    moves_max: int
    uno_session: str                 # the Uno session open at arm time; any other session ends the lease
    moves_used: int = 0
    live_wall: Optional[float] = None
    ended_wall: Optional[float] = None
    ended_reason: Optional[str] = None
    # Monotonic clock facts. In memory only: a restart ends the lease (runtime_restart), so they never reload.
    armed_mono: float = 0.0
    expires_mono: float = 0.0
    proof_saw_rc: bool = False
    last_rc_mono: Optional[float] = None    # newest mode=rc line (RC freshness, and the too_soon gap)
    last_activity_mono: float = 0.0         # newest Orion request or mode=rc line (idle end)
    demo_n: int = 0
    # A roam window only: no speed above this is sent while it is open. In memory only.
    speed_ceiling: Optional[int] = None
    # A roam window only: set when Juniper stopped a roam by hand ("rc_takeover" or "stopped_by_juniper").
    # While it is set a roam start by Orion is refused; a start of hers clears it. In memory only.
    orion_hold: Optional[str] = None

    @property
    def is_window(self) -> bool:
        """A roam window opened from the Hub panel: live at once, no RC proof (free roam spec)."""
        return self.lease_id.startswith(ROAM_WINDOW_LEASE_PREFIX)

    @property
    def armed(self) -> bool:
        return self.status in ("pending_rc_proof", "live")

    def model(self) -> PhysicalBodyOrionSessionV1:
        return PhysicalBodyOrionSessionV1(
            lease_id=self.lease_id, who=self.who, status=self.status, armed_at=_ts(self.armed_wall),
            live_at=None if self.live_wall is None else _ts(self.live_wall),
            expires_at=_ts(self.expires_wall), moves_used=self.moves_used, moves_max=self.moves_max,
            ended_reason=self.ended_reason,
        )

    def row(self) -> dict:
        """The columns the SQLite store keeps (app/store.py save_lease)."""
        return dict(lease_id=self.lease_id, who=self.who, status=self.status, armed_at=self.armed_wall,
                    live_at=self.live_wall, expires_at=self.expires_wall, moves_used=self.moves_used,
                    moves_max=self.moves_max, ended_reason=self.ended_reason, ended_at=self.ended_wall,
                    uno_session=self.uno_session)

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> "Lease":
        return cls(lease_id=str(row["lease_id"]), who=str(row["who"]), status=str(row["status"]),
                   armed_wall=float(row["armed_at"]), expires_wall=float(row["expires_at"]),
                   moves_max=int(row["moves_max"]), uno_session=str(row["uno_session"] or ""),
                   moves_used=int(row["moves_used"] or 0),
                   live_wall=None if row["live_at"] is None else float(row["live_at"]),
                   ended_wall=None if row["ended_at"] is None else float(row["ended_at"]),
                   ended_reason=None if row["ended_reason"] is None else str(row["ended_reason"]))


def new_lease(who: str, *, minutes: int, moves: int, uno_session: str, wall: float, mono: float) -> Lease:
    """Mint a lease on the Pi. The id names who armed it; the uuid makes an old id useless."""
    name = clean_who(who)
    return Lease(lease_id=f"session:{name}:{uuid.uuid4().hex}", who=name, status="pending_rc_proof",
                 armed_wall=wall, expires_wall=wall + minutes * 60.0, moves_max=moves, uno_session=uno_session,
                 armed_mono=mono, expires_mono=mono + minutes * 60.0, last_activity_mono=mono)


def new_window_lease(who: str, *, minutes: int, speed_ceiling: int, uno_session: str, wall: float,
                     mono: float) -> Lease:
    """Mint a roam window lease on the Pi. Live at once: Juniper waived the RC proof for windows on
    2026-12-25 (docs/hardware/orion-body-wiring.md section 5). Same shape as a session lease, so every
    reader of orion_session keeps working."""
    name = clean_who(who)
    return Lease(lease_id=f"{ROAM_WINDOW_LEASE_PREFIX}{name}:{uuid.uuid4().hex}", who=name, status="live",
                 armed_wall=wall, live_wall=wall, expires_wall=wall + minutes * 60.0, moves_max=WINDOW_MOVES_MAX,
                 uno_session=uno_session, armed_mono=mono, expires_mono=mono + minutes * 60.0,
                 last_activity_mono=mono, speed_ceiling=int(speed_ceiling))


def ended_refusal_word(ended_reason: Optional[str]) -> str:
    """The admission word for a request that names an ended lease."""
    if ended_reason == "expired":
        return "lease_expired"
    if ended_reason == "moves_used":
        return "lease_moves_used"
    return "lease_ended"


@dataclass
class Demo:
    """One RC demonstration: what the Uno applied while Juniper drove, sample by sample."""

    action_id: str
    lease_id: str
    who: str
    kind: str                        # arm_proof | drive
    uno_session: Optional[str]
    correlation_id: str
    start_wall: float
    start_mono: float
    last_wall: float
    last_mono: float
    last_applied: tuple[int, int] = (0, 0)
    trace: list[list[int]] = field(default_factory=list)
    truncated: bool = False
    human_label: Optional[str] = None
    label_by: Optional[str] = None

    def _t_ms(self, mono: float) -> int:
        return int(round((mono - self.start_mono) * 1000))

    def add_rc_sample(self, left: int, right: int, wall: float, mono: float) -> None:
        """One mode=rc telemetry line. The last slot is kept for the rest sample that ends the drive."""
        self.last_wall, self.last_mono, self.last_applied = wall, mono, (left, right)
        if self.truncated:
            return
        t_ms = self._t_ms(mono)
        if t_ms > DEMO_TRACE_CAP_S * 1000 or len(self.trace) >= APPLIED_TRACE_MAX_SAMPLES - 1:
            self.truncated = True
            return
        self.trace.append([t_ms, int(left), int(right)])

    def add_rest_sample(self, left: int, right: int, mono: float) -> None:
        """The first line after mode=rc (the Uno back at rest). Left out of a cut trace."""
        if not self.truncated and len(self.trace) < APPLIED_TRACE_MAX_SAMPLES:
            self.trace.append([self._t_ms(mono), int(left), int(right)])
