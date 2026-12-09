"""Orion's needs in the body economy: the need vector (M1) and its drive (M2). Pure: no I/O, no model.

Design: docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md, Patch 1 (shadow only; nothing decides on
it yet). Seams reused (docs/superpowers/specs/2026-12-08-needs-not-cost-seam-inventory.md, row 1): Prime's four
needs come from orion/prime/hunger.py's OWN pure drive functions on the SAME inputs durable-runs already serves
Prime (GET /temporal-self/hunger, the funded event wants, Prime's held concerns) plus orion-prediction GET
/learning-progress. Two body needs come from the physiology tick's own readings.

Each need has a **deficit** in 0..1 whose rest point is 0 (metric gate step 4):

* ``horizon``: the strongest ``hunger.horizon_needs`` / ``hunger.event_horizon_needs`` drive. 0 until half a concern's
  horizon has passed. The RAW drive, never Prime's damped one: damping is Prime's wake pressure, not the need.
* ``surprise``: the strongest ``hunger.surprise_drive`` over the uncited outcome surprisals the hunger read returns.
  0 with no row at or above ln 10.
* ``connection``: ``hunger.connection_drive`` is the share of Juniper's past gaps shorter than the current one, so it
  sits near 0.5 at her median gap. Rest-point fix (M1): deficit = max(0, (p - 0.5) / 0.5), 0 at or below her usual
  gap, 1 past her longest. Too little history (None) is no_history, never calm.
* ``learning``: the strongest ``hunger.learning_drive`` over the series. 0 when every series reads flat.
* ``energy``: the month-end ACTIVITY forecast (spend above the always-on body; orion/physiology/budget.py
  ``energy_activity``) over the activity allowance Juniper set ($30/month, 2026-12-08 Q1):
  deficit = clamp((forecast - allowance) / allowance). 0 while activity runs under the allowance: energy is a limit,
  not an appetite.
* ``heat``: the cabinet reading over the soft line, scaled to the 34 C spinal reflex:
  deficit = clamp((cabinet - soft line) / (reflex - soft line)). 0 below the soft line.

Drive (M2, Keramati and Gutkin 2014): D = (sum_i d_i^P)^(1/P) over the needs read this tick, P = 3 (Juniper
2026-12-08 Q2). P = 1 would let six weak needs look like one strong one; P = infinity is Prime's max. A need not read
is left out and counted in ``unread``: unknown is never 0.

Held concerns by origin (Q6's live check): from the typed fields only, PrimeConcernV1.turn_who
(orion/prime/state.py) and event_ref / event_family. Never by parsing label text: a promise concern saved before
``turn_who`` existed counts as ``promise:origin_unknown``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from orion.prime import hunger as hg
from orion.prime.state import PrimeStateV1, is_promise_concern
from orion.schemas.physiology import (
    ENERGY,
    HEAT,
    NEED_IDS,
    PhysiologyConstraintReadingV1,
    PhysiologyNeedsV1,
    PhysiologyNeedV1,
)

DRIVE_P = 3.0  # [Juniper 2026-12-08, Q2]
# Needs computed and stored but kept OUT of the drive until they pass the metric gate (step 4: seen to return to
# rest on live data). learning: two prediction series, both read "worse" for the whole first week (issue #4845).
DRIVE_EXCLUDED = {"learning": "metric_gate_pending"}
HEAT_REFLEX_C = 34.0  # the spinal heat reflex (orion/physiology/body.py docstring): deficit 1 there
CONNECTION_REST = 0.5  # Juniper's median gap: connection_drive's value at her usual silence
# Energy activity numbers the Budget organ writes on the energy reading's detail (budget.energy_activity).
ACTIVITY_FORECAST_KEY = "activity_forecast_usd"
ACTIVITY_ALLOWANCE_KEY = "activity_allowance_usd"

_CODE_RE = re.compile(r"[^a-z0-9_.-]+")


def _clamp01(x: float) -> float:
    return 0.0 if not math.isfinite(x) else min(1.0, max(0.0, x))


def drive(deficits: Iterable[Optional[float]], p: float = DRIVE_P) -> Optional[float]:
    """M2: (sum d^p)^(1/p) over the known deficits; None when none is known."""
    vals = [float(d) for d in deficits if d is not None and math.isfinite(float(d))]
    if not vals:
        return None
    if p <= 0:
        raise ValueError("p must be positive")
    return sum(max(0.0, d) ** p for d in vals) ** (1.0 / p)


def connection_deficit(p: float) -> float:
    """M1's rest-point fix: 0 at or below Juniper's median gap (p = 0.5), 1 past her longest gap (p = 1)."""
    return _clamp01((float(p) - CONNECTION_REST) / (1.0 - CONNECTION_REST))


def _need(name: str, deficit: Optional[float] = None, *, raw: Optional[float] = None,
          source_at: Optional[datetime] = None, no_reading: Optional[str] = None) -> PhysiologyNeedV1:
    if no_reading is not None:
        return PhysiologyNeedV1(need=name, raw=raw, source_at=source_at, no_reading=no_reading)
    return PhysiologyNeedV1(need=name, deficit=round(_clamp01(deficit or 0.0), 6),
                            raw=None if raw is None else round(float(raw), 6), source_at=source_at)


def _when(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        return v if v.tzinfo is not None else None
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


# --- Prime's four needs ----------------------------------------------------------------------------------------


def horizon_need(state: Optional[PrimeStateV1], now: datetime, *, events: Optional[Mapping[str, Any]] = None,
                 taken_on: Iterable[str] = (), horizon_of: Optional[Callable[[Any], Any]] = None) -> PhysiologyNeedV1:
    """The strongest raw horizon drive over Prime's held concerns and unheld funded event wants. ``state`` None:
    Prime's state was not read (unread)."""
    if state is None:
        return _need("horizon", no_reading="unread")
    drives = [d for _n, d, *_ in hg.horizon_needs(state, now, taken_on=taken_on, horizon_of=horizon_of)]
    drives += [d for _n, d, *_ in hg.event_horizon_needs(state, now, dict(events) if events else None)]
    top = max(drives, default=0.0)
    return _need("horizon", top, raw=top, source_at=now)


def surprise_need(inputs: Optional[Mapping[str, Any]]) -> PhysiologyNeedV1:
    """The strongest outcome-surprisal drive in the hunger read (TemporalHungerInputsV1). None: unread."""
    if inputs is None:
        return _need("surprise", no_reading="unread")
    drives = [hg.surprise_drive(float(s.get("surprise_nats") or 0.0)) for s in inputs.get("surprises") or []]
    top = max(drives, default=0.0)
    return _need("surprise", top, raw=top, source_at=_when(inputs.get("as_of")))


def connection_need(inputs: Optional[Mapping[str, Any]], now: datetime) -> PhysiologyNeedV1:
    if inputs is None:
        return _need("connection", no_reading="unread")
    times = [t for t in (_when(x) for x in ((inputs.get("juniper") or {}).get("message_times") or [])) if t]
    p = hg.connection_drive(times, now)
    at = max(times) if times else None
    if p is None:
        return _need("connection", source_at=at, no_reading="no_history")
    return _need("connection", connection_deficit(p), raw=p, source_at=at)


def learning_need(learning: Optional[Mapping[str, Any]]) -> PhysiologyNeedV1:
    """orion-prediction GET /learning-progress as read. None: unread (off or failed).

    A DEFICIT only when skill is getting WORSE (1 - p of the drop). Prime's hunger.learning_drive also wakes on a
    significant improvement (salience: something changed); as a homeostatic deficit an improvement is rest, so
    "better" and "flat" read 0 here (Orion's review of PR #4852, question 1)."""
    if learning is None:
        return _need("learning", no_reading="unread")
    drives = [hg.learning_drive(s.get("direction"), s.get("p_value")) for s in learning.get("series") or []
              if s.get("direction") == "worse"]
    top = max(drives, default=0.0)
    as_of = learning.get("as_of")
    return _need("learning", top, raw=top, source_at=_when(f"{as_of}T00:00:00+00:00") if as_of else None)


# --- the two body needs ----------------------------------------------------------------------------------------


def heat_need(reading: Optional[PhysiologyConstraintReadingV1], *, reflex_c: float = HEAT_REFLEX_C) -> PhysiologyNeedV1:
    if reading is None or reading.level is None or reading.budget is None:
        return _need("heat", no_reading="no_reading")
    soft = float(reading.budget)
    span = reflex_c - soft
    level = float(reading.level)
    deficit = _clamp01((level - soft) / span) if span > 0 else (1.0 if level >= soft else 0.0)
    return _need("heat", deficit, raw=level, source_at=reading.source_at)


def energy_need(reading: Optional[PhysiologyConstraintReadingV1]) -> PhysiologyNeedV1:
    if reading is None or reading.level is None:
        return _need("energy", no_reading="no_reading")
    fc = reading.detail.get(ACTIVITY_FORECAST_KEY)
    allow = reading.detail.get(ACTIVITY_ALLOWANCE_KEY)
    if not isinstance(fc, (int, float)) or isinstance(fc, bool):
        # The first ~24 h of a local month: too few priced hours to forecast (budget.energy_ask says so).
        why = str(reading.detail.get("activity_no_reading") or "")
        return _need("energy", source_at=reading.source_at,
                     no_reading="no_history" if why.startswith("forecast_needs") else "no_price")
    if not isinstance(allow, (int, float)) or isinstance(allow, bool) or allow <= 0:
        return _need("energy", raw=float(fc), source_at=reading.source_at, no_reading="no_allowance")
    return _need("energy", (float(fc) - float(allow)) / float(allow), raw=float(fc), source_at=reading.source_at)


# --- concern origins -------------------------------------------------------------------------------------------


def _code(v: Any, cap: int = 60) -> str:
    s = _CODE_RE.sub("_", str(v or "").strip().lower()).strip("_")
    return (s[:cap] or "unknown")


def concern_origin(c: Any) -> str:
    """One held concern's origin key, from typed fields only (module docstring)."""
    if is_promise_concern(c):
        return "promise:origin_unknown" if not c.turn_who else f"promise:{_code(c.turn_who)}"
    if c.event_family:
        return f"event_want:{_code(c.event_family)}"
    if c.event_ref:
        return f"event:{_code(str(c.event_ref).split(':', 1)[0])}"
    return "own_prose"


def concern_origins(state: Optional[PrimeStateV1]) -> Optional[dict[str, int]]:
    """Open held concerns (not graded) counted by origin. None: Prime's state was not read."""
    if state is None:
        return None
    out: dict[str, int] = {}
    for c in state.concerns:
        if c.graded is not None:
            continue
        k = concern_origin(c)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


# --- the vector ------------------------------------------------------------------------------------------------


def need_vector(now: datetime, constraints: Sequence[PhysiologyConstraintReadingV1], *,
                prime_state: Optional[PrimeStateV1], hunger_inputs: Optional[Mapping[str, Any]],
                learning: Optional[Mapping[str, Any]], events: Optional[Mapping[str, Any]] = None,
                taken_on: Iterable[str] = (), horizon_of: Optional[Callable[[Any], Any]] = None,
                p: float = DRIVE_P) -> PhysiologyNeedsV1:
    """M1 + M2 for one tick. Every input that was not read is None (its need reads unread, never 0)."""
    by = {c.constraint: c for c in constraints}
    needs = [
        horizon_need(prime_state, now, events=events, taken_on=taken_on, horizon_of=horizon_of),
        surprise_need(hunger_inputs),
        connection_need(hunger_inputs, now),
        learning_need(learning),
        energy_need(by.get(ENERGY)),
        heat_need(by.get(HEAT)),
    ]
    assert tuple(n.need for n in needs) == NEED_IDS
    excluded = {n.need: DRIVE_EXCLUDED[n.need] for n in needs if n.need in DRIVE_EXCLUDED and n.deficit is not None}
    d = drive((n.deficit for n in needs if n.need not in DRIVE_EXCLUDED), p)
    return PhysiologyNeedsV1(needs=needs, drive=None if d is None else round(d, 6), p=p,
                             unread=sum(1 for n in needs if n.deficit is None),
                             concern_origins=concern_origins(prime_state), excluded_from_drive=excluded or None)


def deficits(needs: Optional[PhysiologyNeedsV1]) -> dict[str, Optional[float]]:
    """need -> deficit (None when not read) from a stored vector."""
    if needs is None:
        return {n: None for n in NEED_IDS}
    got = {n.need: n.deficit for n in needs.needs}
    return {n: got.get(n) for n in NEED_IDS}


__all__ = [
    "ACTIVITY_ALLOWANCE_KEY", "ACTIVITY_FORECAST_KEY", "CONNECTION_REST", "DRIVE_P", "HEAT_REFLEX_C",
    "concern_origin", "concern_origins", "connection_deficit", "connection_need", "deficits", "drive",
    "energy_need", "heat_need", "horizon_need", "learning_need", "need_vector", "surprise_need",
]
