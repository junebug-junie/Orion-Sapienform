"""Organ 4 Choice: a want bids against posted prices (body economy Patch C1, SHADOW).

Design: docs/superpowers/specs/2026-10-23-organism-body-economy-design.md, "Organ 4: Choice" and
Organ 2's "Reservations".

    net       = family_weight x value_rank - sum_k price_k x cost_k
    fund if net > 0, else defer with reason = the binding constraint
    placement = the acceptable lane with the minimum sum price x cost

Units. A posted price is want-value per unit of the constraint's BUDGET (dual ascent runs on the
normalized excess), so ``cost_k`` is the want's cost as a fraction of constraint k's budget.

What is charged in C1, and what is not (said in every decision's warnings, never silently 0):

* ``lane:<role>``: slot-seconds (``ActCostV2.gpu_slot_s_by_lane``, the family's p90) over the lane's
  capacity (slots x window). A swap seat unloaded right now (0 slots: diffusion while gpu2 serves
  agent-gpu2) is priced against one nominal slot and warned ``swap_seat_unloaded``: the pool would
  load it, and the eviction cost is placement's (Patch E), not priced here.
* ``attention:juniper``: messages (``juniper_msgs``) over the daily cap. Under pacing (2026-11-10)
  the posted price is the per-message threshold x the cap, so the charge is that threshold per
  message, and a price deferral's ``retry_after_sec`` is when the day's allowance relieves it.
* ``energy`` (needs-not-cost M5, 2026-12-09): watt-hours are measured per act now (``wh_by_host``, filled on
  close; ~75% of closed acts, 7 d to 2026-12-08). A family with measured acts is charged
  ``(Wh / 1000) x tariff / (activity allowance over the price horizon)`` (a fraction of the budget the energy price
  is posted against) times the posted energy price: the same form as the lane charge. Wh is the p90 of the
  family's summed ``wh_by_host`` over its 30-day window (``appetite.act_wh``: NULL, and 0.0 on a slot-holding act,
  are unmeasured). A family with no measured act carries ``unpriced:energy:wh_by_host_unmeasured`` on that decision
  only. Off (``MarketContext.energy_charge`` False, ORION_PHYSIOLOGY_ENERGY_CHARGE=off): unpriced on every decision.
* ``heat``, ``claude``: per-act heat (``heat_c_by_host``) and Claude limit events are still not filled on any
  act, so they are listed as ``unpriced:<constraint>`` instead of charged at 0. Heat is not charged from
  watt-hours: energy already charges the same watts (no double charge). The spinal heat reflex still applies.

Reservations (Organ 2, replay R6). Each funded bid reserves its cost on the constraints it would
use. A later bid on a CAPACITY line (a lane, Juniper's cap) is admitted only if
``forecast use + reservations + its cost <= the line``: forecast use is the trailing measured use
(persistence, as the price itself). Heat, energy and claude are not capacity lines: they are never
reserved against, so a hot room cannot become a veto here (anti-windup).

Reservation lifetime (Patch C3a). In shadow a funded want's real act may never run (today's gate
vetoes it), and a reservation nobody uses biases every later bid toward deferral. So a reservation
lives only as long as the act it stands for:

* released when the act closes (``release``: durable runs at their terminal, cortex-orch when the
  dispatch returns);
* before the act opens, it expires at the earlier of one act-length (the family's expected seconds,
  120 s .. one lane window) and the END OF THE WANT'S WINDOW: no act by then, no reservation;
* when the producer reports the act opened (``mark_opened``: durable runs at their first pool
  grant), it is re-anchored to one act-length from the open, then released at the close;
* a producer that reports opens and queues long (``reserve_at_open``: durable runs wait a median
  ~1.3-1.6 h for a grant) reserves PENDING: nothing is held until the open, and a pending
  reservation lapses at the end of the want's window if the act never opens.

Tier 1 reserved share: per lane, the p75 of Tier 1's own hourly use over 14 days, as a share of
the lane, capped at 50%. Tier 1 pays no lane price while its reservations fit inside that share;
Tier 2's capacity line on that lane is the rest.

Exploration floor, a weekly quota (Patch C3a). A Tier 2 family under 5% of Tier 2's effort over the
rolling 7 days is funded anyway when only the PRICE said defer (never past a capacity line, never
with zero hunger). Each floor fund raises the family's share, so the floor stops by itself at 5%;
there is no per-window rate limit (C1's once-per-lane-window rule starved families: R7 failed).
Nothing counted yet (``funded_seeded`` false): no floor. What is counted:

* live, since attention patch 3b (``seed_started``): ACTS STARTED per family, from the act ledger
  (``grammar_acts.opened_at``), plus this process's own floor funds until the next seed. Funded bids
  measured how often a family bids, not who got effort (retro leisure: 73% of Tier 2 funded bids
  from 5 sessions; spec 2026-11-07, decided 2026-11-10 item 4);
* the older replays (``seed_funded``): funded wants from ``want_ledger`` plus every own funded
  decision, deduplicated by ``decision_id`` (the C3a rule they replay).

Holdback stays the allocator's own; Choice does not randomize.

Prime's regulate charge (Orion Prime step 3, orion/physiology/prime_charge.py). ``decide(..., prime=sig)``
adds a temporary, bounded charge (slow) or credit (quicken) to the want's charge, listed in ``why`` as
``prime:<direction>``: ``magnitude x family_weight``, magnitude <= 0.5, so a want ranked above the middle
of its family's history still beats it. The exploration floor and the capacity line work as before. A
quicken credit is never applied to a want ranked 0 (never a mandate). The decision's ``charge`` and ``net``
include Prime's part; ``cost_frac`` and ``prices_seen`` do not (it is not a posted price).
The caller passes only a signal in force for the want's family (the market process checks the family's
receptors, the arm and the flag); ``decide`` itself applies whatever it is handed.

The organ's refusal (curiosity replica patch 4, ``prime_charge.PrimeChargeRefusalV1``). ``decide(...,
prime=sig, prime_refusal=r)`` with ``r`` refusing exactly ``sig``: the charge is NOT applied (0, so the
decision is the one without the signal) and ``why`` says "Prime's slow charge refused by curiosity.replica:
<reason>" with the amount it would have been. A refusal of another signal is ignored.

The consent gate (attention patch 3d, orion/physiology/consent.py). ``decide(..., consent_rules=...)`` asks
it FIRST for a want that carries a ``consent_request`` (``consent_gate``). ``refuse`` or ``needs_consent``:
deferred, reason ``consent``, nothing priced or reserved. ``allow``: decided as any want, with the verdict
stored on the decision. A want without a request never reaches the gate, so its decision is unchanged.

Personality values (rev 4 Move 2, ``orion/physiology/personality_values.py``). ``decide(..., personality=term)``:
the ``care`` arm multiplies the want's value by ``1 + 0.5 x care`` before the percentile and reads the family
weight from ``ctx.weights`` (with source (c)); the ``holdback`` arm prices care 0 and reads
``ctx.weights_holdback`` (without (c)). Both bind. The arm, care, endorsement, the rank and net WITHOUT care
are appended to the decision's ``warnings`` as ``personality:...`` lines (``trace_warnings``). No term (flag
off): decided exactly as before, with no ``personality:`` line.

Pure apart from the ``ReservationBook`` it is handed (in-memory; durable-runs owns one).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.physiology.appetite import (
    ActRecord,
    FamilyAppetite,
    estimate_cost,
    holds_no_slot,
    hunger,
    lane_hunger_seed,
    rank_value,
    want_intensity,
)
from orion.physiology.consent import ConsentRules, consent_verdict
from orion.physiology.families import FamiliesConfig, FamilyConfig
from orion.physiology.personality_values import TRACE_PREFIX, ARM_HOLDBACK, PersonalityTerm, trace_warnings
from orion.physiology.prime_charge import PrimeChargeRefusalV1, PrimeRegulationV1
from orion.physiology.prime_charge import amount as prime_amount
from orion.physiology.prime_charge import refusal_for as prime_refusal_for
from orion.physiology.prime_charge import refused_clause as prime_refused_clause
from orion.physiology.prime_charge import why_clause as prime_why_clause
from orion.physiology.weights import FamilyWeight
from orion.schemas.physiology import (
    ATTENTION_JUNIPER,
    CLAUDE,
    ENERGY,
    HEAT,
    LANE_PREFIX,
    PhysiologyConstraintReadingV1,
    PhysiologyStateV1,
)
from orion.schemas.physiology_want import ConsentVerdictV1, WantDecisionV1, WantV1

STALE_AFTER_SEC = 360.0              # design: the price is stale after 3 ticks
UNAVAILABLE_RETRY_SEC = 120.0        # one physiology tick
EXPLORATION_FLOOR = 0.05
TIER1_SHARE_CAP = 0.5
TIER1_SHARE_Q = 0.75
TIER1_LOOKBACK = timedelta(days=14)
RESERVATION_MIN_SEC = 120.0
DISPLACED_LOOKBACK = timedelta(hours=1)
FLOOR_WINDOW = timedelta(days=7)
FLOOR_TIER = 2
# Hand-run verification bids (deploy checks, probes, replays): never counted by the floor.
SYNTHETIC_PRODUCERS = frozenset({"deploy-verification", "probe", "replay", "test"})
MAX_LISTED = 10
CAPACITY_CONSTRAINTS_PREFIX = (LANE_PREFIX, ATTENTION_JUNIPER)
# Per-act cost fields not filled on any act yet (said on every decision; never charged at 0). Energy left this map in
# needs-not-cost M5: its warning is per family now (a family with no measured wh_by_host act).
UNMEASURED = {HEAT: "heat_c_by_host", CLAUDE: "claude_limit_events"}
HOURS_PER_MONTH = 730.0   # the Budget organ's month (orion/physiology/budget.py HOURS_PER_MONTH)
DEFAULT_ENERGY_HORIZON_SEC = 6 * 3600.0   # the energy price's horizon (budget.DEFAULT_SPECS) when unread


def energy_charge_item(reading: Optional[PhysiologyConstraintReadingV1], wh: Optional[float], *, enabled: bool = True
                       ) -> tuple[Optional[tuple[float, float, Optional[float]]], Optional[str]]:
    """needs-not-cost M5: (the energy charge item (cost_frac, Wh, None), warning). The cost fraction is the act's
    dollars over the activity allowance spread over the price's horizon:

        cost_frac = (Wh / 1000) x tariff $/kWh / (allowance $/month x horizon_h / 730)

    so a posted price of 1 charges an act that would spend the whole horizon's share of the allowance a full unit of
    want-value, as a lane charge does for a whole window of slot time. Unpriced (warning, no item) when the charge
    is off, the family has no measured act, or the reading has no tariff, no allowance or no price. Never 0."""
    if not enabled:
        return None, "unpriced:energy:charge_off"
    if wh is None:
        return None, "unpriced:energy:wh_by_host_unmeasured"
    if reading is None or reading.price is None:
        return None, "unpriced:energy:no_energy_price"
    d = reading.detail or {}
    tariff, allow = d.get("latest_rate_usd_per_kwh"), d.get("activity_allowance_usd")
    if not isinstance(tariff, (int, float)) or isinstance(tariff, bool) or not math.isfinite(tariff) or tariff < 0:
        return None, "unpriced:energy:no_tariff"
    if not isinstance(allow, (int, float)) or isinstance(allow, bool) or not math.isfinite(allow) or allow <= 0:
        return None, "unpriced:energy:no_activity_allowance"
    horizon_s = reading.price.horizon_sec or DEFAULT_ENERGY_HORIZON_SEC
    share = float(allow) * (horizon_s / 3600.0) / HOURS_PER_MONTH
    usd = float(wh) / 1000.0 * float(tariff)
    return (usd / share, float(wh), None), None


# --- reservations ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Reservation:
    want_id: str
    family: str
    tier: int
    constraint: str
    amount: float               # in the constraint's own unit (slot-s, messages)
    expires_at: datetime
    net: float
    ttl_sec: float = RESERVATION_MIN_SEC   # one act-length: re-anchored from the open (mark_opened)
    opened: bool = False
    # A producer that reports its act's open (``reserve_at_open``: durable runs, which wait in the
    # pool's queue for hours) holds nothing until the open: pending reservations count against no
    # line, and lapse at the end of the want's window if the act never opens.
    pending: bool = False


@dataclass(frozen=True)
class FundedWant:
    """One entry the exploration floor counts: an act started (``acts_started``: ``decision_id`` is the
    act id, ``at`` its open), or a funded decision (a want_ledger row or this process's own)."""
    decision_id: str
    at: datetime
    family: str
    tier: int


def acts_started(acts: Iterable[ActRecord], families: "FamiliesConfig | Mapping[str, FamilyConfig]", now: datetime) -> list[FundedWant]:
    """The floor's count (patch 3b): every act of a configured family that OPENED in the rolling
    week, tagged with its family's tier. Pure; the act history is the market's own 30-day read."""
    since = now - FLOOR_WINDOW
    out = []
    for a in acts:
        cfg = families.get(a.family)
        if cfg is not None and a.opened_at is not None and since <= a.opened_at <= now:
            out.append(FundedWant(f"act:{a.act_id}", a.opened_at, a.family, cfg.tier))
    return out


class ReservationBook:
    """Funded bids' reserved costs, until close (``release``) or expiry. Plus the recent deferrals,
    so a funded bid can name what it displaced. In-memory: a restart releases everything (the
    reserved acts then show up in the measured use instead)."""

    def __init__(self) -> None:
        self._r: list[Reservation] = []
        self._deferred: deque[tuple[datetime, str, Optional[str], float]] = deque(maxlen=500)
        # decision_id -> funded want, the rolling FLOOR_WINDOW: want_ledger rows + this process's own.
        self._funded: dict[str, FundedWant] = {}
        self.funded_seeded = False
        # Patch 3b: the floor counts acts started (``seed_started``) plus this process's own floor
        # funds, kept for the whole rolling week across seeds (``_own_floor``): a floor fund of a family
        # nobody obeys never becomes an act, and must still count or the floor never stops itself.
        self.counts_acts = False
        self._own_floor: dict[str, FundedWant] = {}

    def _prune(self, now: datetime) -> None:
        self._r = [r for r in self._r if r.expires_at > now]
        while self._deferred and now - self._deferred[0][0] > DISPLACED_LOOKBACK:
            self._deferred.popleft()

    def total(self, constraint: str, now: datetime, *, tier: Optional[int] = None) -> float:
        self._prune(now)
        return sum(r.amount for r in self._r if r.constraint == constraint and not r.pending
                   and (tier is None or r.tier == tier))

    def holders(self, constraint: str, now: datetime) -> list[Reservation]:
        self._prune(now)
        return sorted((r for r in self._r if r.constraint == constraint and not r.pending), key=lambda r: r.expires_at)

    def add(self, r: Reservation) -> None:
        self._r.append(r)

    def release(self, want_id: str) -> int:
        """The want's act closed (or will never run): its reservations end now."""
        n = len(self._r)
        self._r = [r for r in self._r if r.want_id != want_id]
        return n - len(self._r)

    def mark_opened(self, want_id: str, at: datetime) -> int:
        """The want's act opened at ``at``: its reservations now run one act-length from the open
        (no longer capped by the want's window); a pending one starts holding now. A reservation
        that already lapsed stays gone."""
        self._prune(at)
        n = 0
        out = []
        for r in self._r:
            if r.want_id == want_id and not r.opened:
                r = Reservation(r.want_id, r.family, r.tier, r.constraint, r.amount,
                                at + timedelta(seconds=r.ttl_sec), r.net, r.ttl_sec, True, False)
                n += 1
            out.append(r)
        self._r = out
        return n

    # --- the exploration floor's weekly count ----------------------------------------------------
    def seed_funded(self, rows: "Sequence[FundedWant]", now: datetime) -> None:
        """Merge the ledger's funded wants of the rolling week. This process's own decisions the
        ledger has not written yet stay; the same decision is never counted twice (decision_id)."""
        for r in rows:
            self._funded[r.decision_id] = r
        self.funded_seeded = True
        self._prune_funded(now)

    def seed_started(self, rows: "Sequence[FundedWant]", now: datetime) -> None:
        """Patch 3b: REPLACE the acts part of the floor's count with the acts started over the rolling
        week (one row per act, ``decision_id`` = the act id, ``at`` = its open). Own floor funds stay
        for the week. A floor fund whose act later opens is then counted twice: an over-count of that
        family's effort, so the floor stops sooner, never later."""
        self._funded = {r.decision_id: r for r in rows}
        self.counts_acts = True
        self.funded_seeded = True
        self._prune_funded(now)

    def note_funded(self, decision_id: str, family: str, tier: int, at: datetime, *, floor: bool = False) -> None:
        """An own funded decision. Counting acts (``seed_started``), only a floor fund counts (kept for
        the week, across seeds): that keeps the quota self-limiting."""
        if self.counts_acts:
            if floor:
                self._own_floor[decision_id] = FundedWant(decision_id, at, family, tier)
            return
        self._funded[decision_id] = FundedWant(decision_id, at, family, tier)

    def _prune_funded(self, now: datetime) -> None:
        since = now - FLOOR_WINDOW
        for d in (self._funded, self._own_floor):
            for k in [k for k, r in d.items() if r.at < since]:
                del d[k]

    def funded_share(self, family: str, tier: int, now: datetime) -> Optional[float]:
        """``family``'s share of its tier's counted effort over the rolling week (acts started, or funded
        wants for the older replays); None when the tier has none (every hungry family is under the floor)."""
        self._prune_funded(now)
        in_tier = [r for r in (*self._funded.values(), *self._own_floor.values()) if r.tier == tier and r.at <= now]
        if not in_tier:
            return None
        return sum(1 for r in in_tier if r.family == family) / len(in_tier)

    def note_deferred(self, now: datetime, want_id: str, lane: Optional[str], net: float) -> None:
        self._deferred.append((now, want_id, lane, net))

    def displaced_on(self, lane: Optional[str], net: float, now: datetime) -> list[str]:
        self._prune(now)
        return [w for (_, w, ln, n) in reversed(self._deferred) if ln == lane and n < net][:MAX_LISTED]

    def snapshot(self, now: datetime) -> list[dict]:
        self._prune(now)
        return [{"want_id": r.want_id, "family": r.family, "tier": r.tier, "constraint": r.constraint,
                 "amount": round(r.amount, 3), "expires_at": r.expires_at.isoformat(), "opened": r.opened,
                 "pending": r.pending}
                for r in self._r]


# --- market context ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class MarketContext:
    families: FamiliesConfig
    appetite: Mapping[str, FamilyAppetite]
    weights: Mapping[str, FamilyWeight]
    tier1_share: Mapping[str, float] = field(default_factory=dict)   # lane role -> reserved share 0..0.5
    # lane role -> Tier 1's own slot-seconds in the last window (acts closed inside it). Part of the
    # lane's measured level: Tier 2's line subtracts only the UNUSED rest of Tier 1's share.
    tier1_recent_use: Mapping[str, float] = field(default_factory=dict)
    lane_window_sec: float = 3600.0
    stale_after_sec: float = STALE_AFTER_SEC
    # Personality values (rev 4): the family weights WITHOUT source (c), read by the holdback arm. None:
    # the holdback arm reads ``weights`` (no (c) was computed, so both are the same).
    weights_holdback: Optional[Mapping[str, FamilyWeight]] = None
    # needs-not-cost M5: charge measured energy (ORION_PHYSIOLOGY_ENERGY_CHARGE). False: energy unpriced everywhere.
    energy_charge: bool = True


def tier1_reserved_share(acts: Sequence[ActRecord], families: FamiliesConfig, lane: str, capacity_slot_s: float,
                         now: datetime, *, window_sec: float = 3600.0) -> float:
    """p75 of Tier 1's own hourly slot-seconds on ``lane`` over 14 days, as a share of the lane's
    capacity, capped at 50%. An act's slot-seconds land in the hour its work ended (``ActRecord.done_at``). 0 when the capacity
    is unknown or 0 (nothing to reserve a share of)."""
    if not (capacity_slot_s and capacity_slot_s > 0):
        return 0.0
    since = now - TIER1_LOOKBACK
    n_hours = int(TIER1_LOOKBACK.total_seconds() // window_sec)
    hourly = [0.0] * n_hours
    for a in acts:
        cfg = families.get(a.family)
        done = a.done_at  # closed_at; an output_used act's producer close (appetite.ActRecord.done_at)
        if cfg is None or cfg.tier != 1 or done is None or not (since <= done < now):
            continue
        by_lane = (a.cost or {}).get("gpu_slot_s_by_lane")
        if not isinstance(by_lane, dict):
            continue
        v = by_lane.get(lane)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            i = min(n_hours - 1, int((done - since).total_seconds() // window_sec))
            hourly[i] += float(v)
    hourly.sort()
    pos = TIER1_SHARE_Q * (len(hourly) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(hourly) - 1)
    p75 = hourly[lo] * (1 - (pos - lo)) + hourly[hi] * (pos - lo)
    return min(TIER1_SHARE_CAP, p75 / capacity_slot_s)


# --- the bid ----------------------------------------------------------------------------------------

def build_context(families: FamiliesConfig, acts: Sequence[ActRecord], uses: Sequence[Any],
                  state: Optional[PhysiologyStateV1], now: datetime, *, lane_window_sec: float = 3600.0,
                  weights: Optional[Mapping[str, FamilyWeight]] = None,
                  event_history: Optional[Mapping[str, Sequence[Any]]] = None,
                  only_families: Optional[Iterable[str]] = None) -> MarketContext:
    """Everything a bid reads besides the want, the prices and the book: per-family appetite,
    today's weights and Tier 1's reserved share per lane. (The floor's weekly funded shares live on
    the ReservationBook: they come from want_ledger, not act history.) ``event_history``: family ->
    the intensities of its past event wants (want_ledger), an event want's rank reference: floats, or
    ``(intensity, graded)`` pairs, of which only the family's current grading counts (issue #3364).
    ``only_families``: build the appetite for these families only (a bid's decision reads only its own
    family's appetite; building all of them was most of a bid's time, issue #3382). None: every family."""
    from orion.physiology.appetite import build_family_appetite
    from orion.physiology.weights import weights_now

    ev = event_history or {}
    keep = None if only_families is None else frozenset(only_families)
    app = {f: build_family_appetite(c, acts, now, event_intensities=ev.get(f, ()))
           for f, c in families.families.items() if c.bids and (keep is None or f in keep)}
    w = dict(weights) if weights is not None else weights_now(families, acts, uses, now)
    t1: dict[str, float] = {}
    t1_use: dict[str, float] = {}
    for a in acts:
        cfg = families.get(a.family)
        done = a.done_at
        if (cfg is None or cfg.tier != 1 or done is None
                or not (now - timedelta(seconds=lane_window_sec) <= done <= now)):
            continue
        by_lane = (a.cost or {}).get("gpu_slot_s_by_lane")
        if isinstance(by_lane, dict):
            for ln, v in by_lane.items():
                if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                    t1_use[str(ln)] = t1_use.get(str(ln), 0.0) + min(float(v), lane_window_sec)
    if state is not None:
        for r in state.constraints:
            if r.constraint.startswith(LANE_PREFIX) and r.budget:
                t1[r.constraint[len(LANE_PREFIX):]] = tier1_reserved_share(
                    acts, families, r.constraint[len(LANE_PREFIX):], r.budget, now, window_sec=lane_window_sec)
    return MarketContext(families=families, appetite=app, weights=w, tier1_share=t1, tier1_recent_use=t1_use,
                         lane_window_sec=lane_window_sec)



def _readings(state: PhysiologyStateV1) -> dict[str, PhysiologyConstraintReadingV1]:
    return {c.constraint: c for c in state.constraints}


def _price(r: Optional[PhysiologyConstraintReadingV1]) -> tuple[Optional[float], Optional[str]]:
    if r is None or r.price is None:
        return None, None
    return float(r.price.value), r.price.bind_state


def _decision(want: WantV1, now: datetime, *, tier: int, outcome: str, reason: str, **kw) -> WantDecisionV1:
    return WantDecisionV1(decision_id=f"{want.want_id}@{now.isoformat()}", want_id=want.want_id, family=want.family,
                          producer=want.producer, verb=want.verb, object_ref=want.object_ref, tier=tier,
                          decided_at=now, outcome=outcome, reason=reason, want=want, **kw)


def unavailable(want: WantV1, now: datetime, *, why: str, state: Optional[PhysiologyStateV1] = None) -> WantDecisionV1:
    """The market itself could not be read (no families config, no act history): deferred,
    ``physiology_unavailable``. Never funded by default."""
    age = (now - state.generated_at).total_seconds() if state is not None else None
    return _decision(want, now, tier=want.tier, outcome="deferred", reason="physiology_unavailable",
                     binding_constraint="physiology_unavailable", retry_after_sec=UNAVAILABLE_RETRY_SEC,
                     state_tick_id=state.tick_id if state is not None else None,
                     state_age_sec=round(age, 1) if age is not None else None,
                     why=f"the market could not be read: {why}; the caller keeps its own gate")


def consent_gate(want: WantV1, rules: Optional[ConsentRules], now: datetime, *,
                 families: Optional[FamiliesConfig] = None) -> tuple[Optional[ConsentVerdictV1], Optional[WantDecisionV1]]:
    """The consent gate (attention patch 3d, orion/physiology/consent.py), before anything is priced.

    (None, None): the want carries no consent request (decided exactly as before). (verdict, None): allowed;
    the caller attaches the verdict to its decision. (verdict, deferral): refused or missing consent; the
    deferral is the decision (reason ``consent``, never admitted by ``bind_verdict``). It runs FIRST, before
    the family lookup and the body state, so an unknown family or a stale body (both "no answer", which a
    binding producer admits) can never let a non-consented act through."""
    req = want.consent_request
    if req is None:
        # A (family, verb) with a consent rule must ask: the gate's guarantee cannot rest on producer
        # discipline. Every other want without a request is untouched.
        rule = rules.get(want.family, want.verb) if rules is not None else None
        if rule is None:
            return None, None
        verdict = ConsentVerdictV1(verdict="refuse", rule_id=rule.rule_id,
                                   reason=f"request_missing: {want.family}/{want.verb} has a consent rule, and the "
                                          "want carries no consent request")
    else:
        verdict = consent_verdict(want, req, rules, now)
    if verdict.verdict == "allow":
        return verdict, None
    cfg = families.get(want.family) if families is not None else None
    what = "refused" if verdict.verdict == "refuse" else "needs a standing consent"
    return verdict, _decision(want, now, tier=cfg.tier if cfg is not None else want.tier, outcome="deferred",
                              reason="consent", binding_constraint="consent", consent=verdict,
                              why=f"consent gate: {want.family}/{want.verb} {what} "
                                  f"(rule {verdict.rule_id or 'none'}: {verdict.reason}); never admitted")


def with_personality_arm(decision: WantDecisionV1, personality: Optional[PersonalityTerm]) -> WantDecisionV1:
    """A decision that returned before pricing (unavailable, no lane, capacity) still names its arm, so a
    care-vs-holdback readout sees deferrals in both arms. Unchanged when it already has a trace or no term."""
    if personality is None or any(w.startswith(f"{TRACE_PREFIX}arm=") for w in decision.warnings):
        return decision
    return decision.model_copy(update={"warnings": [*decision.warnings, f"{TRACE_PREFIX}arm={personality.arm}",
                                                    f"{TRACE_PREFIX}care=0:reason=not_priced"]})


def with_consent(decision: WantDecisionV1, verdict: Optional[ConsentVerdictV1]) -> WantDecisionV1:
    """The decision with the gate's (allow) verdict stored on it; unchanged when there was no request."""
    return decision if verdict is None else decision.model_copy(update={"consent": verdict})


def decide(want: WantV1, state: Optional[PhysiologyStateV1], ctx: MarketContext, book: ReservationBook,
           now: datetime, *, reserve_at_open: bool = False,
           prime: Optional[PrimeRegulationV1] = None,
           prime_refusal: Optional[PrimeChargeRefusalV1] = None,
           consent_rules: Optional[ConsentRules] = None,
           personality: Optional[PersonalityTerm] = None) -> WantDecisionV1:
    """One shadow bid. Never raises on market data: every unknown is a named deferral or warning.
    ``prime``: a Prime regulate signal in force for this family, applied as a charge (module docstring).
    ``prime_refusal``: the organ refused ``prime``; the charge is then not applied, and ``why`` says so.
    ``consent_rules``: config/physiology/consent.yaml, asked only for a want with a ``consent_request``
    (``consent_gate``); a want without one is decided exactly as before."""
    verdict, deferral = consent_gate(want, consent_rules, now, families=ctx.families)
    if deferral is not None:
        return deferral
    return with_personality_arm(with_consent(decide_priced(
        want, state, ctx, book, now, reserve_at_open=reserve_at_open, prime=prime, prime_refusal=prime_refusal,
        personality=personality), verdict), personality)


def decide_priced(want: WantV1, state: Optional[PhysiologyStateV1], ctx: MarketContext, book: ReservationBook,
                  now: datetime, *, reserve_at_open: bool = False,
                  prime: Optional[PrimeRegulationV1] = None,
                  prime_refusal: Optional[PrimeChargeRefusalV1] = None,
                  personality: Optional[PersonalityTerm] = None) -> WantDecisionV1:
    """The pricing core, with NO consent gate. Only for a caller that has already run ``consent_gate`` for
    this want and got no deferral (the market process runs it once, before any read); it attaches the
    verdict with ``with_consent``. Everyone else calls ``decide``."""
    cfg: Optional[FamilyConfig] = ctx.families.get(want.family)
    if cfg is None:
        return _decision(want, now, tier=want.tier, outcome="deferred", reason="unknown_family",
                         binding_constraint="unknown_family",
                         why=f"family {want.family!r} is not in config/physiology/families.yaml")
    if not cfg.bids:
        return _decision(want, now, tier=cfg.tier, outcome="deferred", reason="family_never_bids",
                         binding_constraint="family_never_bids",
                         why=f"{want.family} is Tier 0 (Juniper's turns, perception): it never bids and is never deferred")
    warnings: list[str] = []
    if want.tier != cfg.tier:
        warnings.append(f"tier_mismatch:want={want.tier}:config={cfg.tier}")
    tier = cfg.tier
    age = (now - state.generated_at).total_seconds() if state is not None else None
    if state is None or age is None or age > ctx.stale_after_sec or age < -60.0 or not state.constraints:
        what = "absent" if state is None else (f"stale ({age:.0f} s old)" if age is not None and age > 0 else "unusable")
        return _decision(want, now, tier=tier, outcome="deferred", reason="physiology_unavailable",
                         binding_constraint="physiology_unavailable", retry_after_sec=UNAVAILABLE_RETRY_SEC,
                         state_tick_id=state.tick_id if state is not None else None,
                         state_age_sec=round(age, 1) if age is not None else None, warnings=warnings,
                         why=f"no fresh body state ({what}): the caller keeps its own gate; never funded by default")
    readings = _readings(state)
    prices_seen = {k: round(float(r.price.value), 6) for k, r in readings.items() if r.price is not None}
    app = ctx.appetite.get(want.family)
    if app is None:
        return _decision(want, now, tier=tier, outcome="deferred", reason="physiology_unavailable",
                         binding_constraint="physiology_unavailable", retry_after_sec=UNAVAILABLE_RETRY_SEC,
                         prices_seen=prices_seen, state_tick_id=state.tick_id, state_age_sec=round(age, 1),
                         warnings=warnings, why=f"no act history was read for {want.family}")

    # --- Appetite: intensity, value_rank -----------------------------------------------------------
    # A want whose cost states it holds no GPU slot (``appetite.no_slot_cost``) is placed on no lane
    # and never capacity-checked on one (attention patch 3b; e.g. reading's after-the-read look,
    # whose model time was the read's, already spent and already charged to the read's own act).
    no_slot = holds_no_slot(want.cost.model_dump() if want.cost is not None else None)
    lanes = [] if no_slot else list(want.lanes or cfg.lanes)
    lane_details = {k[len(LANE_PREFIX):]: r.detail for k, r in readings.items() if k.startswith(LANE_PREFIX)}
    seed, seed_lane = lane_hunger_seed(lane_details, lanes)
    h = hunger(app, now, opened_at=want.opened_at, seed_sec=seed, seed_lane=seed_lane)
    if want.intensity is not None:
        inten, ibasis = want.intensity, "producer"
        if want.salience is not None:
            warnings.append("salience_ignored:producer_intensity")
    else:
        inten, ibasis = want_intensity(h.intensity, want.salience)
    holdback = personality is not None and personality.arm == ARM_HOLDBACK
    care = personality.care if personality is not None and not holdback else 0.0
    rank, vbasis, _out = rank_value(app, inten, want.outcome_value, event=want.salience is not None, care=care)
    rank_no_care = rank if care <= 0.0 else rank_value(app, inten, want.outcome_value,
                                                       event=want.salience is not None)[0]
    if want.value_rank is not None:
        warnings.append("value_rank_ignored:market_fills_it")
    weights = ctx.weights_holdback if holdback and ctx.weights_holdback is not None else ctx.weights
    fw = weights.get(want.family)
    weight = fw.weight if fw is not None else cfg.prior_weight
    wbasis = fw.basis if fw is not None else "prior"
    value = weight * rank

    # --- Cost, placement, charge -------------------------------------------------------------------
    cost = estimate_cost(want.cost.model_dump() if want.cost is not None else None, cfg, app)
    for k in UNMEASURED:
        if k in readings:
            warnings.append(f"unpriced:{k}:{UNMEASURED[k]}_unmeasured")
    if cost.unpriced and "gpu_slot_s_by_lane" in cost.unpriced:
        warnings.append("unpriced:lanes:no_slot_history")
    energy_item, energy_warn = energy_charge_item(readings.get(ENERGY), cost.scalars.get("wh"),
                                                  enabled=ctx.energy_charge)
    if energy_warn:
        warnings.append(energy_warn)

    unloaded: set[str] = set()

    def in_window(slot_s: float) -> float:
        # A lane's line is slots x ONE window (the trailing hour). An act holds at most one slot, so
        # inside any window it can use at most one window of slot-seconds: a 5,600 s curiosity hold
        # costs a 1-slot lane its whole hour, not 1.6 hours it does not have.
        return min(slot_s, ctx.lane_window_sec)

    def lane_frac(role: str, slot_s: float) -> tuple[Optional[float], float, Optional[str]]:
        """(cost as a share of the lane, the lane's line in slot-s, warning)."""
        r = readings.get(f"{LANE_PREFIX}{role}")
        if r is None:
            return None, 0.0, None
        budget = r.budget
        warn = None
        if budget is None or budget <= 0:
            # 0 live slots now: a swap seat the pool would load. One nominal slot, no measured use
            # held against it (what ran there ran while it was loaded).
            budget, warn = ctx.lane_window_sec, f"swap_seat_unloaded:{role}"
            unloaded.add(role)
        return in_window(slot_s) / budget, budget, warn

    def tier1_unused(k: str, budget: float) -> float:
        """The part of Tier 1's reserved share it is not using now (measured + reserved)."""
        if not k.startswith(LANE_PREFIX):
            return 0.0
        role = k[len(LANE_PREFIX):]
        share = ctx.tier1_share.get(role, 0.0) * budget
        return max(0.0, share - ctx.tier1_recent_use.get(role, 0.0) - book.total(k, now, tier=1))

    def tier_line(k: str, budget: float) -> float:
        # Tier 2 may use the lane minus what Tier 1's share still holds free; the measured level
        # already contains Tier 1's own use, so the share is not subtracted twice.
        return budget - tier1_unused(k, budget) if tier == 2 else budget

    def lane_level(role: str) -> Optional[float]:
        r = readings.get(f"{LANE_PREFIX}{role}")
        return float(r.level) if r is not None and r.level is not None else None

    def lane_unread(role: str) -> bool:
        # A lane with no reading (stale pool events): its use is unknown, so it is never "empty".
        return role not in unloaded and lane_level(role) is None

    # charges: constraint -> (cost_frac, amount in own unit, line in own unit or None)
    base: dict[str, tuple[float, float, Optional[float]]] = {}
    jmsgs = cost.scalars.get("juniper_msgs")
    jr = readings.get(ATTENTION_JUNIPER)

    def juniper_sent_now() -> float:
        """Messages today as the price must see them: the body's count plus funded messages not yet
        in it (reservations; a sent message's reservation is kept until it lapses, so the count
        covers the body tick's lag). Review finding (2026-11-10): two wants in one tick otherwise
        both buy at the same low price."""
        level = float(jr.level) if jr is not None and jr.level is not None else 0.0
        return level + book.total(ATTENTION_JUNIPER, now)

    def pacing_posted(posted: float) -> float:
        """The attention:juniper price in posted units, re-read at ``juniper_sent_now`` under pacing."""
        if jr is None or jr.detail.get("pacing_mode") != "on" or not jr.budget:
            return posted
        from orion.physiology.attention_pacing import message_price

        allow = float(jr.detail.get("pacing_allowance") or 0.0)
        if allow <= 0:
            return posted
        return max(posted, message_price(juniper_sent_now() / allow) * float(jr.budget))
    if jmsgs and jr is not None and jr.budget:
        base[ATTENTION_JUNIPER] = (jmsgs / jr.budget, jmsgs, jr.budget)
    if energy_item is not None:
        base[ENERGY] = energy_item          # not a capacity line: never reserved against, never a veto
    lane_warn: list[str] = []
    for role, slot_s in cost.lane_slot_s.items():                 # fixed placement: every lane charged
        frac, line, warn = lane_frac(role, slot_s)
        if frac is None:
            lane_warn.append(f"lane_not_in_body:{role}")
            continue
        if warn:
            lane_warn.append(warn)
        base[f"{LANE_PREFIX}{role}"] = (frac, in_window(slot_s), line)

    def charge_of(items: Mapping[str, tuple[float, float, Optional[float]]]) -> tuple[float, dict[str, float]]:
        total, parts = 0.0, {}
        for k, (frac, amount, _line) in items.items():
            p = prices_seen.get(k)
            if p is None:
                continue
            if k == ATTENTION_JUNIPER:
                p = pacing_posted(p)
            if tier == 1 and k.startswith(LANE_PREFIX):
                role = k[len(LANE_PREFIX):]
                share = ctx.tier1_share.get(role, 0.0)
                used = ctx.tier1_recent_use.get(role, 0.0) + book.total(k, now, tier=1)
                if share > 0 and used + amount <= share * (_line or 0.0):
                    parts[k] = 0.0      # inside Tier 1's reserved share: upkeep pays no lane price
                    continue
            parts[k] = p * frac
            total += p * frac
        return total, parts

    def capacity_overflow(items: Mapping[str, tuple[float, float, Optional[float]]]) -> Optional[tuple[str, float]]:
        worst: Optional[tuple[str, float]] = None
        for k, (_frac, amount, line) in items.items():
            if line is None or not k.startswith(CAPACITY_CONSTRAINTS_PREFIX):
                continue
            if k.startswith(LANE_PREFIX):
                role = k[len(LANE_PREFIX):]
                lv = lane_level(role)
                level = 0.0 if role in unloaded else (lv if lv is not None else float("inf"))
            else:
                level = float(jr.level) if jr is not None and jr.level is not None else 0.0
            over = level + book.total(k, now) + amount - tier_line(k, line)
            if over > 1e-9 and (worst is None or over / line > worst[1]) and math.isfinite(over):
                worst = (k, over / line)
        return worst

    chosen: Optional[str] = None
    candidates: list[tuple[float, str, dict]] = []
    one_of_slot = cost.one_of_slot_s
    if lanes and one_of_slot is None and not cost.lane_slot_s:
        # A GPU family with no measured slot time: never "free". Priced at its upper bound, one
        # whole window on whichever lane it lands (an act holds at most one slot), and placed.
        one_of_slot = ctx.lane_window_sec
        warnings.append("lane_cost_unmeasured:priced_at_one_window")
    if (cfg.placement == "one_of" or not cost.lane_slot_s) and lanes and one_of_slot is not None:
        for role in lanes:
            frac, line, warn = lane_frac(role, one_of_slot)
            if frac is None:
                continue
            if lane_unread(role):
                lane_warn.append(f"lane_no_reading:{role}")
                continue
            items = dict(base)
            items[f"{LANE_PREFIX}{role}"] = (frac, in_window(one_of_slot), line)
            ch, _ = charge_of(items)
            candidates.append((ch, role, {"items": items, "warn": warn}))
        if not candidates:
            if any(w.startswith("lane_no_reading:") for w in lane_warn):
                return _decision(want, now, tier=tier, outcome="deferred", reason="physiology_unavailable",
                                 binding_constraint="physiology_unavailable", prices_seen=prices_seen,
                                 state_tick_id=state.tick_id, state_age_sec=round(age, 1),
                                 retry_after_sec=UNAVAILABLE_RETRY_SEC, warnings=warnings + sorted(set(lane_warn)),
                                 why=f"none of {lanes} has a reading: their use is unknown, never empty")
            return _decision(want, now, tier=tier, outcome="deferred", reason="no_acceptable_lane",
                             binding_constraint="no_acceptable_lane", intensity=round(inten, 6), value_rank=round(rank, 6),
                             graded=app.graded, value_basis=vbasis, family_weight=round(weight, 6), weight_basis=wbasis,
                             prices_seen=prices_seen, state_tick_id=state.tick_id, state_age_sec=round(age, 1),
                             warnings=warnings + [f"lanes:{','.join(lanes)}"], retry_after_sec=UNAVAILABLE_RETRY_SEC,
                             why=f"none of {lanes} is a lane the body reads")
        # Placement: the cheapest lane that still has room; else the cheapest lane (deferred on it).
        # A seat with no live slot now (swap seat unloaded, hecate asleep) is a last resort: loading
        # or waking it has a cost this patch does not price (Patch E), so a live seat wins any tie.
        # An unloaded seat satisfies capacity only when it is the want's ONLY lane (its home seat,
        # e.g. painting on diffusion: the pool loads it for this work). Otherwise landing there
        # would evict the seat sharing its card, which nobody pays for yet (Patch E).
        only = len(candidates) == 1
        fits = [c for c in candidates if capacity_overflow(c[2]["items"]) is None
                and (only or c[1] not in unloaded)]
        live = [c for c in candidates if c[1] not in unloaded] or candidates
        pick = min(fits or live, key=lambda c: (c[1] in unloaded, c[0], lanes.index(c[1])))
        chosen = pick[1]
        items = pick[2]["items"]
        if pick[2]["warn"]:
            lane_warn.append(pick[2]["warn"])
    else:
        items = dict(base)
        unread = [k for k in items if k.startswith(LANE_PREFIX) and lane_unread(k[len(LANE_PREFIX):])]
        if unread:
            return _decision(want, now, tier=tier, outcome="deferred", reason="physiology_unavailable",
                             binding_constraint="physiology_unavailable", prices_seen=prices_seen,
                             state_tick_id=state.tick_id, state_age_sec=round(age, 1),
                             retry_after_sec=UNAVAILABLE_RETRY_SEC, warnings=warnings + [f"lane_no_reading:{k}" for k in unread],
                             why=f"{', '.join(unread)} has no reading: its use is unknown, never empty")
        if len(cost.lane_slot_s) == 1:
            chosen = next(iter(cost.lane_slot_s))
    warnings += sorted(set(lane_warn))
    charge, parts = charge_of(items)
    lane_charge = charge
    prime_part = 0.0
    refused = prime_refusal_for(prime, prime_refusal)
    refused_would_be = 0.0
    if prime is not None and refused is not None:
        # Refused by the organ: not applied (no part, no charge); only named in ``why``.
        refused_would_be = prime_amount(prime, weight, value_rank=rank)
    elif prime is not None:
        prime_part = prime_amount(prime, weight, value_rank=rank)
        parts[f"prime:{prime.direction}"] = prime_part
        charge += prime_part
    net = value - charge
    net_no_care = net - weight * (rank - rank_no_care)
    if personality is not None:
        warnings += trace_warnings(personality, rank=rank, rank_without_care=rank_no_care, net=net,
                                   net_without_care=net_no_care)
    cost_frac = {k: round(v[0], 6) for k, v in items.items()}
    common = dict(intensity=round(inten, 6), value_rank=round(rank, 6), graded=app.graded, value_basis=vbasis,
                  family_weight=round(weight, 6), weight_basis=wbasis, prices_seen=prices_seen, cost_frac=cost_frac,
                  charge=round(charge, 6), net=round(net, 6), lane=chosen, state_tick_id=state.tick_id,
                  state_age_sec=round(age, 1))
    hunger_s = f"hunger {h.unfunded_sec or 0:.0f} s ({h.basis}, tau {app.tau_sec:.0f} s {app.tau_basis})"
    if ibasis == "salience":
        hunger_s = f"event salience {inten:.2f} over {hunger_s}"
    if care > 0.0:
        hunger_s += f"; care {care:.2f} for tendency {personality.tendency_id}, rank {rank_no_care:.2f} without it"
    head = (f"{want.family}: weight {weight:.2f} ({wbasis}) x rank {rank:.2f} ({vbasis}; intensity {inten:.2f}, "
            f"{hunger_s}) - charge {charge:.3f} = net {net:+.3f}")
    if prime is not None and refused is not None:
        head += "; " + prime_refused_clause(prime, refused, would_be=refused_would_be)
    elif prime is not None:
        head += "; " + prime_why_clause(prime, value=value, lane_charge=lane_charge, prime=prime_part, net=net)

    over = capacity_overflow(items)
    if over is None and chosen in unloaded and cfg.placement == "one_of" and len(lanes) > 1:
        # Every live seat is full; the only room is a seat that would have to be loaded (evicting
        # its card-mate). Not funded on that alone until placement prices the swap (Patch E).
        over = (f"{LANE_PREFIX}{chosen}", 0.0)
        warnings.append(f"only_room_on_unloaded_seat:{chosen}")
    if over is not None:
        k, frac_over = over
        holders = book.holders(k, now)
        if holders:
            retry = max(0.0, (holders[0].expires_at - now).total_seconds())
        else:
            r = readings.get(k)
            slots = (r.detail.get("slots") if r is not None else None) or 1
            retry = frac_over * (items[k][2] or 0.0) / max(int(slots), 1) if k.startswith(LANE_PREFIX) else None
        book.note_deferred(now, want.want_id, chosen, net)
        return _decision(want, now, tier=tier, outcome="deferred", reason="capacity_reserved", binding_constraint=k,
                         displaced_by=[x.want_id for x in holders][:MAX_LISTED],
                         retry_after_sec=round(retry, 1) if retry is not None else None,
                         warnings=_window_warn(want, cfg, now, retry, warnings), **common,
                         why=f"{head}; {k} is full: forecast use + {len(holders)} reservation(s) + this cost exceed its line by {frac_over:.0%}")

    # The weekly quota: a Tier 2 family under 5% of Tier 2's effort over the rolling 7 days (acts
    # started; ``ReservationBook.seed_started``), counted only once the history was read...
    floor_share = book.funded_share(want.family, tier, now) if book.funded_seeded else None
    # ...and only for a want with some hunger: the floor guarantees a share to families that want,
    # it does not fund a family whose drive just discharged (intensity 0). An event's salience is
    # not hunger: an event on a family that just acted competes on its net, it does not open the
    # floor. Each floor fund raises the family's share, so the quota limits itself.
    drive = inten if ibasis == "producer" else h.intensity
    under_floor = (tier == FLOOR_TIER and book.funded_seeded and drive > 0
                   and (floor_share is None or floor_share < EXPLORATION_FLOOR))
    if net > 0 or under_floor:
        reason = "net_positive" if net > 0 else "exploration_floor"
        if personality is not None:
            # Would it be funded with no care term (its own net, or the exploration floor)? The runaway guard
            # reads this (personality_values.care_funded): a fund that needed care marks its choice care_promoted.
            warnings.append(f"{TRACE_PREFIX}funded_without_care={1 if (net_no_care > 0 or under_floor) else 0}")
        if reason == "exploration_floor":
            what = "acts started" if book.counts_acts else "funded wants"
            fs = (f"no {what} in its tier this week" if floor_share is None
                  else f"{floor_share:.1%} of Tier {tier}'s {what} over 7 days")
            head += f"; under the 5% weekly exploration quota ({fs})"
        secs = cost.scalars.get("seconds")
        ttl = min(ctx.lane_window_sec, max(RESERVATION_MIN_SEC, secs if secs else RESERVATION_MIN_SEC))
        latest = _window_end(want, cfg)
        if reserve_at_open:
            # The producer reports the open: hold nothing until then, lapse at the window's end
            # (one lane window past the decision when the want names no window).
            expires = latest if latest is not None else now + timedelta(seconds=ctx.lane_window_sec)
        else:
            # Before the act opens, a reservation lasts no longer than the want's own window.
            expires = now + timedelta(seconds=ttl)
            if latest is not None and latest < expires:
                expires = latest
        reserved: dict[str, float] = {}
        if expires > now:
            for k, (_frac, amount, line) in items.items():
                if line is not None and k.startswith(CAPACITY_CONSTRAINTS_PREFIX) and amount > 0:
                    book.add(Reservation(want.want_id, want.family, tier, k, amount, expires, net, ttl,
                                         pending=reserve_at_open))
                    reserved[k] = round(amount, 3)
        else:
            warnings.append("window_passed:no_reservation")
        displaced = book.displaced_on(chosen, net, now)
        decision = _decision(want, now, tier=tier, outcome="funded", reason=reason, reserved=reserved,
                             reservation_expires_at=expires if reserved else None, displaced=displaced,
                             warnings=warnings, **common, why=head)
        if want.producer not in SYNTHETIC_PRODUCERS:
            book.note_funded(decision.decision_id, want.family, tier, now, floor=reason == "exploration_floor")
        return decision

    if lane_charge <= 0.0 and prime_part <= 0.0:
        # Nothing to pay and nothing wanted: the family just acted (hunger ~0), so its value is 0.
        book.note_deferred(now, want.want_id, chosen, net)
        sated_why = ("nothing charged, but the event is no bigger than this family's usual events"
                     if vbasis.startswith("event:") else "nothing charged, but no hunger to fund (the family's last act just closed)")
        return _decision(want, now, tier=tier, outcome="deferred", reason="sated", binding_constraint=None,
                         retry_after_sec=None, warnings=warnings, **common, why=f"{head}; {sated_why}")
    # Deferred on price: the constraint with the largest price x cost binds.
    k = max(parts, key=lambda x: parts[x]) if parts else None
    retry = None
    # A Prime charge binding has no price to decay: the default re-bid re-tests the want's growing hunger.
    if k is not None and k in items and items[k][0] > 0:
        r = readings[k]
        p = r.price
        rest = charge - parts[k]
        needed = max(0.0, (value - rest) / items[k][0])
        # Only a slack price falls. Its guaranteed decay is the slack floor (ceiling / horizon), so
        # this is an upper bound on the wait. binding / exogenous_bind / stuck prices do not fall.
        rate = p.ceiling / p.horizon_sec if p.horizon_sec else None
        if k == ATTENTION_JUNIPER and r.detail.get("pacing_mode") == "on":
            # The pacing price (orion/physiology/attention_pacing.py) does not decay: it falls as the
            # day's allowance grows. Relief = when the allowance makes this want's value beat it.
            from orion.physiology.attention_pacing import relief_sec

            msgs = items[k][1] or 1.0
            retry = relief_sec(juniper_sent_now(), (value - rest) / msgs,
                               allowance_now=float(r.detail.get("pacing_allowance") or 0.0),
                               rate_per_hour=float(r.detail.get("pacing_rate_per_hour") or 0.0),
                               budget=int(r.detail.get("pacing_pace_budget") or 0) or None)
        elif rate and p.bind_state == "slack":
            retry = max(0.0, (p.value - needed) / rate)
    book.note_deferred(now, want.want_id, chosen, net)
    return _decision(want, now, tier=tier, outcome="deferred", reason="price", binding_constraint=k,
                     retry_after_sec=round(retry, 1) if retry is not None else None,
                     warnings=_window_warn(want, cfg, now, retry, warnings), **common,
                     why=f"{head}; {k or 'no constraint'} binds")


def _window_end(want: WantV1, cfg: FamilyConfig) -> Optional[datetime]:
    """The end of the want's useful window: its own ``window.latest``, else ``opened_at`` + the
    family's deferrable window, else unknown (None). A perishable family (window 0) without an
    explicit ``latest`` is treated as unknown here, not as already over."""
    if want.window.latest is not None:
        return want.window.latest
    if want.opened_at is not None and cfg.deferrable_window_s:
        return want.opened_at + timedelta(seconds=cfg.deferrable_window_s)
    return None


def _window_warn(want: WantV1, cfg: FamilyConfig, now: datetime, retry: Optional[float], warnings: list[str]) -> list[str]:
    latest = _window_end(want, cfg)
    if retry is not None and latest is not None and now + timedelta(seconds=retry) > latest:
        return warnings + ["expires_before_relief"]
    return warnings


__all__ = [
    "consent_gate",
    "decide_priced",
    "with_consent",
    "with_personality_arm",
    "EXPLORATION_FLOOR",
    "FLOOR_TIER",
    "FLOOR_WINDOW",
    "FundedWant",
    "MarketContext",
    "SYNTHETIC_PRODUCERS",
    "Reservation",
    "ReservationBook",
    "acts_started",
    "STALE_AFTER_SEC",
    "build_context",
    "decide",
    "tier1_reserved_share",
    "unavailable",
]
