"""Organ 3 Appetite: wants that grow hungry (body economy Patch C1, SHADOW).

Design: docs/superpowers/specs/2026-10-23-organism-body-economy-design.md, "Organ 3: Appetite".
The R2 drive template applied to every want family:

* **Level.** ``intensity = 1 - exp(-t / tau)``, where ``t`` is the time the family has gone
  unfunded: since its last act closed (the act is the discharge, so a close resets it to 0).
  ``tau`` is the family's own rhythm: the median gap between consecutive closes over 30 days
  (at least 5 gaps), else its ``deferrable_window_s``. At ``t = tau`` intensity is 0.63.
* **Seed from the body.** Waiting deferrable self-work beside a lane (Patch B1's
  ``deferrable_queued`` / ``deferrable_waiting_sec`` on ``lane:<role>``) is hunger that is
  already visible. A want whose acceptable lanes have queued work is at least that hungry.
* **Rest.** A close sets ``t`` to 0. With no want and no close, intensity rises toward 1 and
  stays there: a family starved for days reads as a drive (design: "drives are read, not declared").

**Event wants.** A want that carries an event (``WantV1.salience``, how unusual the event is for
its source) has ``intensity = max(hunger, salience)``: an unusual event can win before the family's
clock is due, and a want with no event is hunger alone (attention as the want competition, patch 1).

**Event rank (patch 2).** An event want is ranked against the family's own EVENT history: the
intensities the market recorded for the family's past event wants (``want_ledger``, 30 days, one
per want), not against the hunger-only act history, as a strict-below share (rest point 0). Against hunger history a salient event ranked
near 1.0 almost every time (patch 1 review). Fewer than ``EVENT_HISTORY_MIN`` past events: there is
no reference yet, so the want is ranked as every want was before (basis ``event_cold:<basis>``).
**Same grading only (issue #3364).** A past event decided while the family was ungraded was ranked on intensity
alone (and, before the family had acts, its hunger counted from the want's own open, so its intensity was just its
salience). It is not comparable with an event ranked on intensity x expected outcome. A caller that knows how each
past event was decided passes ``(intensity, graded)`` pairs; only the events decided with the family's grading NOW
are its reference (a pair whose grading is unknown, ``None``, is dropped too). Plain floats (no grading known) are
kept, as before. Live 2026-11-14: 120 ungraded camera-ask events (3 of them near 0) under 16 graded ones gave a
vehicle ask (expected answer 0.135) rank 0.025, so it was funded.

**Hunger from the want's own open (#3640).** A family configured ``hunger_from: want_opened``
(``config/physiology/families.yaml``) is not a recurring drive: each want is a debt with its own birth
time. Its hunger counts from the want's ``opened_at`` even after the family has closed acts (no close of
another want resets it, and no lane seed raises it), its tau is its ``deferrable_window_s`` (the close
rhythm is not its clock), and its rank is that intensity itself, never scaled by the family's mean outcome
(basis ``want_opened:<graded|ungraded>``): the family's close-gap history
measures a different clock, so it is not a reference. durable.intention: the want opens at the promise's
time, so a take-on's rank is the age of the promise (Juniper 2026-11-18), low for a fresh promise.

**value_rank** is the market's one common unit: this want's ``intensity x outcome_value`` as a
percentile (mid-rank) of the SAME family's last 30 days of acts, each act's intensity
reconstructed from its own gap since the previous close. Fewer than ``ACT_HISTORY_MIN`` such acts: too few to
rank among, so the rank is the intensity itself (basis ``short_history``; none at all: ``no_history``). A new family leaves
this rule after ten acts. One that acts less than about twice a week stays on it, so after a long wait it ranks near 1. A percentile
among one to nine values is mostly noise: anything under the lowest scores exactly 0. Live 2026-12-25 one letter chore
bid nine times at rank 0 (held eight) while its intensity rose from 0.34 to 0.45, against one past value. Families are never compared on their
raw outcome units (nats, P(upheld), ...).

**graded**: a family with at least 30 graded closes in 30 days. A graded close has an outcome
from its producer or the horizon resolver; an ``expired`` close (the act was never produced) is
not a grade. An ungraded family's outcome_value is 1, so its rank rests on intensity alone, and
it is labelled ``ungraded`` everywhere.

**Cost estimate**: per ``ActCostV2`` field, the want's own value, else the family's definitional
``fixed_cost``, else the 90th percentile of the family's history ("unknown fields priced at their
90th percentile"), else None (unpriced, and said so). Not 0.

Pure: the caller passes the act history and ``now``.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.physiology.families import FamilyConfig
from orion.physiology.personality_values import care_multiplier

WINDOW = timedelta(days=30)
GRADED_MIN_CLOSES = 30
TAU_MIN_GAPS = 5
TAU_FLOOR_SEC = 60.0
GRADED_SOURCES = frozenset({"producer", "resolver"})
COST_QUANTILE = 0.9
EVENT_HISTORY_MIN = 10
ACT_HISTORY_MIN = 10    # past acts a percentile needs; the same number as EVENT_HISTORY_MIN
SCALAR_COST_FIELDS = ("seconds", "gpu_seconds", "tokens", "watts", "juniper_msgs", "claude_limit_events")
OUTPUT_USED_SIGNAL = "output_used"  # orion/grammar/output_used.py; not imported: this module stays light


@dataclass(frozen=True)
class ActRecord:
    """One ``grammar_acts`` row, as much as Appetite, weights and Choice read of it."""
    act_id: str
    family: str                                   # grammar_acts.actor
    opened_at: Optional[datetime]
    closed_at: Optional[datetime]
    outcome_value: Optional[float] = None
    outcome_source: Optional[str] = None         # producer | resolver | expired | None
    signal_id: Optional[str] = None
    cost: Mapping[str, Any] = field(default_factory=dict)   # cost_json (ActCostV2 shape) or {}
    # grammar_acts.outcome_note: tells a close that never ran ("failed: ...") from a real 0. Read by
    # weights' source (d); None for callers that do not read it (then (d) is not computed).
    outcome_note: Optional[str] = None

    @property
    def graded(self) -> bool:
        return (self.closed_at is not None and self.outcome_value is not None
                and self.outcome_source in GRADED_SOURCES and math.isfinite(self.outcome_value))

    # An ``output_used`` act (act consequence bets, Patch 1b) bets that another organ uses its output. Its
    # producer's "I made it" close does not close the row: the resolver closes it at the first use, or 24 h after
    # the open. Appetite and the Tier 1 lane share price PRODUCTION, as they did before the switch (spec non-goal:
    # no change to the body economy). So for such an act they read when the work ended and whether it made
    # something from what the producer's close left on the row: the deferral writes the producer's wall time as
    # ``cost.seconds`` (orion/grammar/act_ledger.py fill_close_cost, source producer). Every other act reads
    # ``closed_at`` and its graded outcome, exactly as before.

    def _producer_seconds(self) -> Optional[float]:
        s = (self.cost or {}).get("seconds")
        if isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s) and s >= 0:
            return float(s)
        return None

    @property
    def done_at(self) -> Optional[datetime]:
        """When the act's work ended: ``closed_at``; for an ``output_used`` act, its producer's close (open +
        the producer's wall time), else its close."""
        if self.signal_id == OUTPUT_USED_SIGNAL and self.opened_at is not None:
            s = self._producer_seconds()
            if s is not None:
                return self.opened_at + timedelta(seconds=s)
        return self.closed_at

    @property
    def production_grade(self) -> Optional[float]:
        """The outcome appetite prices: the graded outcome; for an ``output_used`` act, whether it produced
        (the producer's 0 is a 0; a producer close that deferred to the use grade is a 1; no producer close is
        no grade, like an expired act)."""
        if self.signal_id != OUTPUT_USED_SIGNAL:
            return float(self.outcome_value) if self.graded else None
        if self.closed_at is not None and self.outcome_source == "producer" and self.outcome_value is not None:
            return float(self.outcome_value) if math.isfinite(self.outcome_value) else None
        if self.opened_at is not None and self._producer_seconds() is not None:
            return 1.0
        return None


def intensity(unfunded_sec: Optional[float], tau_sec: float) -> float:
    """0 at a fresh close, 1 - 1/e at one tau, toward 1 after. Unknown time is 0, never 1."""
    if unfunded_sec is None or not math.isfinite(unfunded_sec) or unfunded_sec <= 0:
        return 0.0
    return 1.0 - math.exp(-unfunded_sec / max(tau_sec, TAU_FLOOR_SEC))


def _quantile(vals: Sequence[float], q: float) -> float:
    v = sorted(vals)
    if len(v) == 1:
        return v[0]
    pos = q * (len(v) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] * (1 - (pos - lo)) + v[hi] * (pos - lo)


def mid_rank(x: float, history: Sequence[float]) -> float:
    """Percentile of x within history, mid-rank (ties count half). Empty history: undefined."""
    if not history:
        raise ValueError("mid_rank needs a history")
    below = sum(1 for h in history if h < x)
    equal = sum(1 for h in history if h == x)
    return (below + 0.5 * equal) / len(history)


@dataclass(frozen=True)
class FamilyAppetite:
    family: str
    tau_sec: float
    tau_basis: str                     # rhythm:<n gaps> | deferrable_window
    last_close_at: Optional[datetime]
    n_closes: int
    n_graded: int
    graded: bool
    mean_outcome: Optional[float]      # over graded closes; None if none
    values: tuple[float, ...]          # intensity x outcome per historical act (the rank's reference)
    cost_q: Mapping[str, float] = field(default_factory=dict)         # scalar field -> p90
    lane_slot_s_q: Mapping[str, float] = field(default_factory=dict)  # lane -> p90 slot-s (acts that used it)
    total_slot_s_q: Optional[float] = None                            # p90 of per-act slot-s summed over lanes
    n_costed: int = 0
    # needs-not-cost M5 (issue #4717): p90 of the per-act SUM of ``wh_by_host`` over the family's acts in the window,
    # and how many acts carried a measured value (``act_wh``: NULL, and 0.0 on an act that held a GPU slot, are
    # unmeasured and skipped, never 0). None: no measured act (the decision says unpriced:energy).
    wh_q: Optional[float] = None
    n_wh: int = 0
    # Intensities of the family's past event wants (want_ledger, 30 days): an event want's reference.
    event_values: tuple[float, ...] = ()
    # FamilyConfig.hunger_from: ``last_close`` (the drive) or ``want_opened`` (each want's own clock).
    hunger_from: str = "last_close"
    # FamilyConfig.event_rank: ``history`` (percentile among past event wants) or ``salience`` (the want's own).
    event_rank: str = "history"


def build_family_appetite(cfg: FamilyConfig, acts: Iterable[ActRecord], now: datetime, *,
                          event_intensities: Sequence[Any] = ()) -> FamilyAppetite:
    """The family's appetite state from its last 30 days of acts (acts of other families ignored).
    ``event_intensities``: the intensities of the family's past event wants (event rank), each a float or an
    ``(intensity, graded)`` pair (``same_grading_events``)."""
    since = now - WINDOW
    mine = [a for a in acts if a.family == cfg.family]
    closes = sorted(a.done_at for a in mine if a.done_at is not None and a.done_at <= now)
    last_close = closes[-1] if closes else None
    in_win = [a for a in mine if (a.opened_at or a.closed_at) is not None and (a.opened_at or a.closed_at) >= since
              and (a.opened_at or a.closed_at) <= now]
    win_closes = [c for c in closes if c >= since]
    gaps = [(b - a).total_seconds() for a, b in zip(win_closes, win_closes[1:]) if (b - a).total_seconds() > 0]
    want_clock = cfg.hunger_from == "want_opened"
    if len(gaps) >= TAU_MIN_GAPS and not want_clock:
        tau, basis = max(_quantile(gaps, 0.5), TAU_FLOOR_SEC), f"rhythm:{len(gaps)}"
    else:
        tau, basis = max(cfg.deferrable_window_s, TAU_FLOOR_SEC), "deferrable_window"
    graded_acts = [a for a in in_win if a.production_grade is not None]
    graded = len(graded_acts) >= GRADED_MIN_CLOSES
    mean_out = (sum(a.production_grade for a in graded_acts) / len(graded_acts)) if graded_acts else None
    # Reference values: each act's intensity at its own open (its gap since the previous close).
    values: list[float] = []
    for a in sorted(in_win, key=lambda x: x.opened_at or x.closed_at):
        if want_clock:
            break         # close gaps are not this family's clock: no rank reference (hunger_from want_opened)
        t0 = a.opened_at or a.closed_at
        k = bisect_left(closes, t0)      # closes[k-1]: the last close before t0 (closes is sorted)
        if k == 0:
            continue      # the family's first act: its hunger is unknown, not 0 or 1
        i = intensity((t0 - closes[k - 1]).total_seconds(), tau)
        if graded:
            if a.production_grade is None:
                continue  # a graded family ranks graded acts only
            values.append(i * a.production_grade)
        else:
            values.append(i)
    # Cost history (ActCostV2 fields; None means not measured and is skipped, never 0).
    scal: dict[str, list[float]] = {}
    lanes: dict[str, list[float]] = {}
    totals: list[float] = []
    whs: list[float] = []
    n_costed = 0
    for a in in_win:
        c = a.cost or {}
        if not c:
            continue
        n_costed += 1
        wh = act_wh(c)
        if wh is not None:
            whs.append(wh)
        for k in SCALAR_COST_FIELDS:
            v = c.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0:
                scal.setdefault(k, []).append(float(v))
        by_lane = c.get("gpu_slot_s_by_lane")
        if isinstance(by_lane, dict) and by_lane:
            tot = 0.0
            for lane, v in by_lane.items():
                if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0:
                    lanes.setdefault(str(lane), []).append(float(v))
                    tot += float(v)
            totals.append(tot)
    return FamilyAppetite(
        family=cfg.family, tau_sec=tau, tau_basis=basis, last_close_at=last_close, n_closes=len(win_closes),
        n_graded=len(graded_acts), graded=graded, mean_outcome=mean_out, values=tuple(values),
        cost_q={k: _quantile(v, COST_QUANTILE) for k, v in scal.items()},
        lane_slot_s_q={k: _quantile(v, COST_QUANTILE) for k, v in lanes.items()},
        total_slot_s_q=_quantile(totals, COST_QUANTILE) if totals else None, n_costed=n_costed,
        wh_q=_quantile(whs, COST_QUANTILE) if whs else None, n_wh=len(whs),
        hunger_from=cfg.hunger_from,
        event_rank=cfg.event_rank,
        event_values=same_grading_events(event_intensities, graded))


def _finite_nonneg(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        return None
    return float(v)


def act_wh(cost: Optional[Mapping[str, Any]]) -> Optional[float]:
    """One act's measured watt-hours: the SUM of ``wh_by_host`` over hosts (the map is per host, e.g.
    ``{"circe": 13.6}``). None (unmeasured, never 0) when the map is NULL / absent / not a map / has no finite value,
    or when it sums to 0.0 on an act that held a GPU slot (a slot-holding act drew power: 0 is a missed fill).
    needs-not-cost M5, issue #4717."""
    if not cost:
        return None
    by_host = cost.get("wh_by_host")
    if not isinstance(by_host, Mapping) or not by_host:
        return None
    vals = [x for x in (_finite_nonneg(v) for v in by_host.values()) if x is not None]
    if not vals:
        return None
    total = sum(vals)
    if total == 0.0:
        lanes = cost.get("gpu_slot_s_by_lane")
        held = sum(x for x in (_finite_nonneg(v) for v in lanes.values()) if x is not None) if isinstance(lanes, Mapping) else 0.0
        if held > 0.0:
            return None
    return total


def wh_summary(acts: Iterable[ActRecord]) -> dict[str, Any]:
    """Per family: acts in ``acts``, how many carry a measured ``wh_by_host`` (``act_wh``), and the p90 / mean of
    those. NULLs and slot-holding zeros are skipped like every other cost field (issue #4717)."""
    out: dict[str, dict[str, Any]] = {}
    for a in acts:
        row = out.setdefault(a.family, {"acts": 0, "measured": 0, "_v": []})
        row["acts"] += 1
        wh = act_wh(a.cost)
        if wh is not None:
            row["measured"] += 1
            row["_v"].append(wh)
    for row in out.values():
        v = row.pop("_v")
        row["wh_p90"] = round(_quantile(v, COST_QUANTILE), 4) if v else None
        row["wh_mean"] = round(sum(v) / len(v), 4) if v else None
    return dict(sorted(out.items()))


def same_grading_events(events: Iterable[Any], graded: bool) -> tuple[float, ...]:
    """The finite intensities of past events decided with grading ``graded`` (module docstring, issue #3364).
    A float is kept (its grading is not known to the caller); an ``(intensity, graded)`` pair (tuple or list) is kept only when
    its ``graded`` is exactly ``graded`` (``None``, unknown, is dropped)."""
    out: list[float] = []
    for e in events:
        if isinstance(e, (tuple, list)):        # a list: the same pair after a JSON round trip (review finding)
            if len(e) != 2 or not isinstance(e[1], bool) or e[1] != graded:
                continue
            e = e[0]
        if isinstance(e, (int, float)) and not isinstance(e, bool) and math.isfinite(e):
            out.append(float(e))
    return tuple(out)


@dataclass(frozen=True)
class Hunger:
    unfunded_sec: Optional[float]
    intensity: float
    basis: str           # since_last_close | since_opened | lane_seed:<lane> | unknown


def lane_hunger_seed(lane_details: Mapping[str, Mapping[str, Any]], lanes: Sequence[str]) -> tuple[Optional[float], Optional[str]]:
    """The longest wait of queued deferrable self-work beside any of ``lanes`` (Patch B1's
    ``deferrable_queued`` / ``deferrable_waiting_sec``), or (None, None) when none is queued or unread."""
    best: tuple[Optional[float], Optional[str]] = (None, None)
    for lane in lanes:
        d = lane_details.get(lane) or {}
        q, w = d.get("deferrable_queued"), d.get("deferrable_waiting_sec")
        if isinstance(q, int) and q > 0 and isinstance(w, (int, float)) and math.isfinite(w):
            if best[0] is None or w > best[0]:
                best = (float(w), lane)
    return best


def hunger(app: FamilyAppetite, now: datetime, *, opened_at: Optional[datetime] = None,
           seed_sec: Optional[float] = None, seed_lane: Optional[str] = None) -> Hunger:
    """Time unfunded and the intensity it gives. From the last close (it resets the drive); a
    family that never closed an act counts from the want's own ``opened_at``, and so does every want of a
    ``hunger_from: want_opened`` family (a close does not reset another want's clock, and no lane seed
    applies); otherwise the lane seed is a floor. Nothing known: intensity 0 (unknown is not "starving")."""
    t, basis = None, "unknown"
    if app.hunger_from == "want_opened" and opened_at is not None:
        # The want's own age only: no lane seed either (other work's wait is not this want's age, and
        # would read a fresh promise as old).
        t = max(0.0, (now - opened_at).total_seconds())
        return Hunger(unfunded_sec=t, intensity=intensity(t, app.tau_sec), basis="since_opened")
    if app.last_close_at is not None:
        t, basis = max(0.0, (now - app.last_close_at).total_seconds()), "since_last_close"
    elif opened_at is not None:
        t, basis = max(0.0, (now - opened_at).total_seconds()), "since_opened"
    if seed_sec is not None and (t is None or seed_sec > t):
        t, basis = seed_sec, f"lane_seed:{seed_lane}"
    return Hunger(unfunded_sec=t, intensity=intensity(t, app.tau_sec), basis=basis)


def want_intensity(hunger_intensity: float, salience: Optional[float]) -> tuple[float, str]:
    """(intensity, basis): ``max(hunger, salience)``. basis ``salience`` when the event is the larger
    part, else ``hunger``. No salience (a clock want): hunger alone."""
    if salience is None or not math.isfinite(salience):
        return hunger_intensity, "hunger"
    s = min(1.0, max(0.0, float(salience)))
    return (s, "salience") if s > hunger_intensity else (hunger_intensity, "hunger")


def rank_value(app: FamilyAppetite, want_intensity: float, outcome_value: Optional[float], *,
               event: bool = False, care: float = 0.0) -> tuple[float, str, float]:
    """(value_rank, value_basis, outcome used). Graded: rank of intensity x expected outcome (the
    producer's, else the family mean). Ungraded: outcome 1. Under ACT_HISTORY_MIN past acts: rank = intensity.
    ``event``: the want carries an event, so it ranks against the family's past event wants
    (basis ``event:<graded|ungraded>``); under EVENT_HISTORY_MIN of them, as before (``event_cold:<basis>``).
    ``care`` (personality rev 4, Move 2; ``orion.physiology.personality_values``): this want's value is
    multiplied by ``1 + BETA x care`` BEFORE the percentile; the history is not. care 0 is exactly the
    rank without it."""
    mult = care_multiplier(care)
    if app.graded:
        out = outcome_value if outcome_value is not None else (app.mean_outcome if app.mean_outcome is not None else 1.0)
        basis = "graded"
    else:
        out, basis = 1.0, "ungraded"
    if event and app.event_rank == "salience":
        # For good, not only while cold: this family's events all sit in their source's top tenth, so a rank among them
        # is close to a random number and the lowest would score 0 and be refused (attention winner design, step 3).
        return min(1.0, max(0.0, want_intensity * mult)), "event_salience", out
    x = want_intensity * out * mult
    if event and len(app.event_values) >= EVENT_HISTORY_MIN:
        # Past events carry no producer outcome of their own here: each is scaled by the family's
        # expected outcome (the mean, or 1 ungraded), the same multiplier a want without one gets.
        # (A producer outcome_value on the current want is not applied to the history: past events
        # carry the family mean. vision.ask is graded from attention patch 4a, and its producer sends a
        # per-rule outcome, so its current want's x uses that rule's answered share against a history
        # scaled by the family's mean answered share: a rule answered less often than the family mean
        # ranks lower, which is the point of the grade.)
        ref_out = app.mean_outcome if app.graded and app.mean_outcome is not None else 1.0
        ref = [v * ref_out for v in app.event_values]
        # Strict-below, the rule salience itself uses: an event no bigger than the smallest usual one
        # ranks 0 (its rest point). Mid-rank gave tied ordinary events half credit (~0.4), so a free
        # family funded every one of them (patch 2 review).
        return sum(1 for v in ref if v < x) / len(ref), f"event:{basis}", out
    # Cold start: too few past events to rank against, so the rule every want had before (patch 1).
    cold = "event_cold:" if event else ""
    if app.hunger_from == "want_opened":
        # The want's own age IS the rank (#3640, Juniper 2026-11-18): no close-gap history is its reference, and
        # the family's mean outcome does not scale it (an absolute rank x a 0.10 follow-through mean would sink
        # every promise back to ~0, the bug this fixes). ``out`` is returned for the trace only. (An event want of
        # such a family with EVENT_HISTORY_MIN past events took the event branch above.)
        return min(1.0, max(0.0, want_intensity * mult)), f"{cold}want_opened:{basis}", out
    if len(app.values) < ACT_HISTORY_MIN:
        # Too few past acts for a percentile to mean anything (module docstring). The outcome does not scale it, as for a
        # want with no history. That holds for a graded family too, which gets here only if nearly all its acts overlapped.
        return min(1.0, max(0.0, want_intensity * mult)), f"{cold}{'short' if app.values else 'no'}_history", out
    return mid_rank(x, app.values), f"{cold}{basis}", out


@dataclass(frozen=True)
class CostEstimate:
    scalars: Mapping[str, float]            # field -> amount (measured / fixed / p90); "wh": summed wh_by_host (M5)
    lane_slot_s: Mapping[str, float]        # fixed placement: lane -> slot-s
    one_of_slot_s: Optional[float]          # one_of placement: slot-s wherever it lands
    basis: Mapping[str, str]                # field -> want | fixed | p90 | unpriced
    unpriced: tuple[str, ...] = ()


# Attention patch 3b: how a producer says "this act holds no GPU slot". Both are required -- an empty
# slot map AND this basis -- so a measured act cost that merely held no lease (act_ledger writes {})
# copied into a want is never read as the statement by accident.
NO_SLOT_BASIS = "holds_no_slot"


def no_slot_cost() -> dict[str, Any]:
    """The ``WantV1.cost`` fields that state the act holds no GPU slot (``ActCostV2(**no_slot_cost())``)."""
    return {"gpu_slot_s_by_lane": {}, "basis": {"gpu_slot_s_by_lane": NO_SLOT_BASIS}}


def holds_no_slot(want_cost: Optional[Mapping[str, Any]]) -> bool:
    """True when a want's cost states that its act holds no GPU slot (``no_slot_cost``)."""
    if not want_cost:
        return False
    basis = want_cost.get("basis") or {}
    return want_cost.get("gpu_slot_s_by_lane") == {} and basis.get("gpu_slot_s_by_lane") == NO_SLOT_BASIS


def estimate_cost(want_cost: Optional[Mapping[str, Any]], cfg: FamilyConfig, app: FamilyAppetite) -> CostEstimate:
    w = dict(want_cost or {})
    scal: dict[str, float] = {}
    basis: dict[str, str] = {}
    unpriced: list[str] = []
    for k in SCALAR_COST_FIELDS:
        v = w.get(k)
        if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0:
            scal[k], basis[k] = float(v), "want"
        elif k in cfg.fixed_cost:
            scal[k], basis[k] = float(cfg.fixed_cost[k]), "fixed"
        elif k in app.cost_q:
            scal[k], basis[k] = float(app.cost_q[k]), "p90"
        else:
            basis[k] = "unpriced"
            unpriced.append(k)
    lanes_w = w.get("gpu_slot_s_by_lane")
    lane_slot: dict[str, float] = {}
    one_of: Optional[float] = None
    if isinstance(lanes_w, dict) and lanes_w:
        vals = {str(k): float(v) for k, v in lanes_w.items() if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0}
        basis["gpu_slot_s_by_lane"] = "want"
        if cfg.placement == "fixed":
            lane_slot = vals
        else:
            one_of = sum(vals.values())
    elif holds_no_slot(want_cost):
        # The producer states this act holds no GPU slot (attention patch 3b: a follow-up look at a
        # read that already ran). Not "unknown": nothing to estimate.
        basis["gpu_slot_s_by_lane"] = "want"
    elif cfg.lanes:
        if cfg.placement == "fixed":
            lane_slot = {ln: app.lane_slot_s_q[ln] for ln in cfg.lanes if ln in app.lane_slot_s_q}
            basis["gpu_slot_s_by_lane"] = "p90" if lane_slot else "unpriced"
        elif app.total_slot_s_q is not None:
            one_of, basis["gpu_slot_s_by_lane"] = app.total_slot_s_q, "p90"
        else:
            basis["gpu_slot_s_by_lane"] = "unpriced"
        if basis["gpu_slot_s_by_lane"] == "unpriced":
            unpriced.append("gpu_slot_s_by_lane")
    # needs-not-cost M5: watt-hours. The want's own measured map, else the family's p90 (the cost_q path), else
    # unpriced (never 0).
    want_wh = act_wh(w)
    if want_wh is not None:
        scal["wh"], basis["wh_by_host"] = want_wh, "want"
    elif app.wh_q is not None:
        scal["wh"], basis["wh_by_host"] = float(app.wh_q), "p90"
    else:
        basis["wh_by_host"] = "unpriced"
        unpriced.append("wh_by_host")
    return CostEstimate(scalars=scal, lane_slot_s=lane_slot, one_of_slot_s=one_of, basis=basis,
                        unpriced=tuple(unpriced))


__all__ = [
    "ACT_HISTORY_MIN",
    "ActRecord",
    "CostEstimate",
    "act_wh",
    "wh_summary",
    "EVENT_HISTORY_MIN",
    "FamilyAppetite",
    "GRADED_MIN_CLOSES",
    "Hunger",
    "build_family_appetite",
    "estimate_cost",
    "hunger",
    "intensity",
    "lane_hunger_seed",
    "mid_rank",
    "rank_value",
    "same_grading_events",
    "want_intensity",
]
