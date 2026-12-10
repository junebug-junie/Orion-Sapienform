"""Organ 2 Budget and Organ 5's ``strain`` dial, SHADOW (body economy Patch B2).

Every physiology tick, after the Body readings (``orion.physiology.body``), one price per
constraint by the dual-ascent rule in ``orion.physiology.prices`` (with the Patch B rules: bounded
ramp into bind, bind hysteresis, the point sensitivity, provisional/sized ceilings, the stuck check).

What each price charges (``use`` against ``budget``, in the reading's own unit):

* ``heat``: ORION'S OWN heat share in degC, sum over hosts of the short-run sensitivity
  (``config/physiology/heat_sensitivity.yaml``) x watts above the host's baseline / 100, against
  the room's headroom: soft line - (raw cabinet reading - Orion's share). The forecast
  is persistence (the newest cabinet reading). ``exogenous_bind`` (with 0.5 C hysteresis) when the
  room is over the line even with Orion's share at 0: "the room is too hot and my load is not the
  cause". A host whose sensitivity is missing or older than 30 days makes the heat price
  no_reading, never 0. A host asleep (no watts, or hecate's chassis under 150 W) adds nothing.
* ``energy``: the month-end Orion cost forecast (to-date + trailing hourly rate x hours left)
  against the monthly envelope. ``exogenous_bind`` (5% hysteresis) when the always-on floor alone
  (to-date + the p10 hourly cost x hours left) reaches the envelope.
* ``lane:<role>``: lease-seconds asked of the seat in the last hour (``detail.lease_s``: occupied
  slot time plus gap borrowers) against slots x window. A seat with 0 live slots that still holds a
  lease is ``exogenous_bind``. The waiting backlog is hunger, NOT an input here.
* ``attention:juniper``: with pacing ``on`` (2026-11-10, ``orion.physiology.attention_pacing``), the
  price is the pacing threshold: what one more message must be worth, given the messages already
  sent today against what Juniper's waking day has budgeted by now. ``shadow``: today's cap-counted
  outreach, extrapolated to the end of the local day, against the daily cap (dual ascent).
* ``claude``: ``limited`` is ``exogenous_bind`` (the limit resets on its own clock); ``clear`` is a
  use of 0; ``unknown`` is no_reading.

SHADOW: prices are published on ``PhysiologyStateV1`` and read by nothing that decides.

Pure: the caller passes ``now``, the readings, the raw inputs and the carry from the last tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.physiology.body import BodyInputs, priced_hours
from orion.physiology.heat_config import (
    DEFAULT_MAX_AGE_DAYS,
    HeatSensitivityConfig,
    host_sensitivity,
)
from orion.physiology.prices import (
    EXOGENOUS_BIND,
    NO_READING,
    PriceParams,
    bind_with_hysteresis,
    ceiling_for,
    ceiling_run_since,
    is_stuck,
    month_end_forecast,
    step_price,
)
from orion.schemas.physiology import (
    ATTENTION_JUNIPER,
    CLAUDE,
    ENERGY,
    HEAT,
    LANE_PREFIX,
    PhysiologyConstraintReadingV1,
    PhysiologyPriceV1,
    PhysiologyStateV1,
    PhysiologyStrainV1,
)


@dataclass(frozen=True)
class PriceSpec:
    """Per-HOUR rates (scaled to the real tick by ``PriceParams.per_tick``)."""
    eta: float
    max_step: float
    horizon_sec: float
    ceiling: float = 1.0          # provisional (prices.ceiling_for); want-value per unit
    budget_floor: float = 1.0     # in the reading's unit; guards the excess against a ~0 budget

    def params(self, *, budget_floor: Optional[float] = None) -> PriceParams:
        # slack_decay_floor = ceiling / horizon: back to 0 within one horizon after it clears (R3).
        return PriceParams(eta=self.eta, ceiling=self.ceiling, max_step=self.max_step,
                           budget_floor=budget_floor if budget_floor is not None else self.budget_floor,
                           slack_decay_floor=self.ceiling / (self.horizon_sec / 3600.0), bind_ramp=True)


# The replayed heat/energy rule (findings doc: eta = max_step = 0.25/h, 6 h horizon). A lane's
# horizon is its 1 h window, Juniper's a day; their steps are sized so the decay floor
# (ceiling / horizon) never exceeds max_step (the bounded-step rule).
DEFAULT_SPECS: Mapping[str, PriceSpec] = {
    HEAT: PriceSpec(eta=0.25, max_step=0.25, horizon_sec=6 * 3600.0, budget_floor=0.25),
    ENERGY: PriceSpec(eta=0.25, max_step=0.25, horizon_sec=6 * 3600.0),
    "lane": PriceSpec(eta=1.0, max_step=1.0, horizon_sec=3600.0, budget_floor=60.0),
    ATTENTION_JUNIPER: PriceSpec(eta=0.25, max_step=0.25, horizon_sec=24 * 3600.0, budget_floor=1.0),
    CLAUDE: PriceSpec(eta=0.25, max_step=0.25, horizon_sec=6 * 3600.0),
}


@dataclass(frozen=True)
class BudgetConfig:
    tz: str = "America/Denver"
    heat_soft_line_c: float = 31.0
    heat_rearm_c: float = 0.5
    heat_config: Optional[HeatSensitivityConfig] = None
    heat_config_error: Optional[str] = "not_loaded"
    heat_max_age_days: float = DEFAULT_MAX_AGE_DAYS
    # hecate is on demand and not in the short-run fit: under this chassis draw it is asleep.
    hecate_awake_watts: float = 150.0
    energy_rearm_frac: float = 0.05
    # needs-not-cost M5 (Juniper 2026-12-08, Q1: $30/month). Set: the energy price charges Orion's ACTIVITY (spend
    # above the always-on body) against this allowance, so the price moves with Orion's choices; the always-on body
    # is no longer in its use and can never exogenous_bind it. None: the old rule (total forecast vs the envelope).
    energy_activity_allowance_usd: Optional[float] = None
    energy_min_hours: int = 24
    energy_trailing_hours: int = 168
    # Pace the day only after this much of it: one early message is not a day's rate (review).
    juniper_min_elapsed_h: float = 6.0
    # One attention budget (2026-11-10, orion/physiology/attention_pacing.py). "on": the
    # attention:juniper price IS the pacing threshold psi(sent / allowance) (per message, posted per
    # unit of the daily cap). "shadow": the dual-ascent price as before; the pacing price rides in
    # the reading's detail for comparison. Juniper's waking day = the Hub's quiet hours' complement
    # (HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR / _END_HOUR, owner services/orion-hub/.env_example).
    juniper_pacing: str = "on"
    juniper_waking_start_hour: int = 8
    juniper_waking_end_hour: int = 23
    # Warn this many days before a heat sensitivity entry goes stale (it then reads no_reading).
    heat_stale_warn_days: float = 7.0
    # A constraint absent from a tick keeps its carry this long (a lane missing for a tick is
    # unknown, not reset to 0).
    carry_keep_sec: float = 24 * 3600.0
    nominal_tick_sec: float = 120.0
    max_tick_sec: float = 600.0     # after a restart or a gap, never step more than 10 min at once
    specs: Mapping[str, PriceSpec] = field(default_factory=lambda: dict(DEFAULT_SPECS))

    def spec(self, constraint: str) -> PriceSpec:
        return self.specs["lane" if constraint.startswith(LANE_PREFIX) else constraint]


@dataclass(frozen=True)
class _Ask:
    """What one constraint asks of the price rule this tick."""
    use: Optional[float]
    budget: Optional[float]
    exogenous_bind: Optional[bool]     # None: unknown (the use/budget is then no_reading too)
    why: str
    no_reading: Optional[str] = None
    budget_floor: Optional[float] = None
    # Extra numbers for the reading's detail (energy: the activity split), merged by price_state.
    detail: Optional[Mapping[str, Any]] = None


def _f(v: Optional[float], nd: int = 2) -> str:
    return "?" if v is None else f"{v:.{nd}f}"


def _parse_dt(v: Any) -> Optional[datetime]:
    if not isinstance(v, str):
        return None
    try:
        d = datetime.fromisoformat(v)
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# --- one ask per constraint ---------------------------------------------------------------------

def heat_ask(reading: PhysiologyConstraintReadingV1, body: BodyInputs, now: datetime, cfg: BudgetConfig,
             prev_bind: bool) -> _Ask:
    if reading.level is None:
        return _Ask(None, None, None, f"no cabinet reading ({reading.no_reading})", no_reading=reading.no_reading)
    if cfg.heat_config is None:
        reason = f"heat_sensitivity:{cfg.heat_config_error or 'not_loaded'}"
        return _Ask(None, None, None, f"no heat sensitivity config ({reason})", no_reading=reason)
    hw = body.host_watts
    if hw is None or not hw.read_ok:
        return _Ask(None, None, None, "host watts unread", no_reading="read_failed:orion_biometrics_cluster")
    share = 0.0
    parts: list[str] = []
    for host in sorted(set(cfg.heat_config.hosts) | set(hw.watts)):
        watts = hw.watts.get(host)
        entry, sens, why_not = host_sensitivity(cfg.heat_config, host, now, max_age_days=cfg.heat_max_age_days)
        if entry is None and why_not and why_not.startswith("not_fitted"):
            # Not in the fit: it adds nothing only while it is asleep.
            if watts is None or (host == "hecate" and watts < cfg.hecate_awake_watts):
                parts.append(f"{host} asleep")
                continue
            return _Ask(None, None, None, f"{host} is drawing {watts:.0f} W and has no fitted sensitivity",
                        no_reading=f"heat_sensitivity:{why_not}")
        if sens is None:
            return _Ask(None, None, None, f"{host}: {why_not}", no_reading=f"heat_sensitivity:{why_not}")
        if watts is None or not math.isfinite(watts):
            return _Ask(None, None, None, f"{host}: no watts this hour", no_reading=f"no_watts:{host}")
        over = max(0.0, float(watts) - entry.baseline_watts)
        c = sens * over / 100.0
        share += c
        parts.append(f"{host} +{over:.0f} W x {sens:.2f} = {c:.2f} C")
    cabinet = float(reading.level)
    room = cabinet - share
    bind = bind_with_hysteresis(prev_bind, floor_use=room, budget=cfg.heat_soft_line_c, rearm_margin=cfg.heat_rearm_c)
    budget = max(0.0, cfg.heat_soft_line_c - room)
    why = (f"cabinet {cabinet:.1f} C; Orion's share {share:.2f} C (2 h step response: a short-run lower bound) "
           f"[{'; '.join(parts) or 'no host'}]; room without Orion {room:.1f} C vs line {cfg.heat_soft_line_c:.1f} C")
    if bind:
        why = "room over the line without Orion's load (not my load); " + why
    return _Ask(share, budget, bind, why)


def _local_month_bounds(now: datetime, tz: ZoneInfo) -> tuple[datetime, datetime]:
    local = now.astimezone(tz)
    start = datetime(local.year, local.month, 1, tzinfo=tz)
    end = datetime(local.year + (local.month == 12), local.month % 12 + 1, 1, tzinfo=tz)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


#: A 730-hour month (8,760 h / 12), for $/month wording only.
HOURS_PER_MONTH = 730.0


def energy_ask(reading: PhysiologyConstraintReadingV1, body: BodyInputs, now: datetime, cfg: BudgetConfig,
               prev_bind: bool) -> _Ask:
    env = reading.budget
    if reading.level is None:
        return _Ask(None, env, None, f"no energy reading ({reading.no_reading})", no_reading=reading.no_reading)
    if env is None or env <= 0:
        return _Ask(None, None, None, "no monthly envelope set", no_reading="no_envelope")
    month_start, month_end = _local_month_bounds(now, ZoneInfo(cfg.tz))
    # Complete hours only: the hour still filling has partial kWh and would drag the rate and floor.
    hours = [h for h in body.energy.hours
             if h.hour_start >= month_start and (now - h.hour_start).total_seconds() >= 3600.0]
    usd = [h.kwh * rate for h, rate, how in priced_hours(hours, body.energy.prices) if rate is not None]
    if len(usd) < cfg.energy_min_hours:
        return _Ask(None, env, None, f"{len(usd)} priced hours this month (< {cfg.energy_min_hours})",
                    no_reading=f"forecast_needs_{cfg.energy_min_hours}h",
                    detail={"activity_no_reading": f"forecast_needs_{cfg.energy_min_hours}h"})
    trail = usd[-cfg.energy_trailing_hours:]
    rate = sum(trail) / len(trail)
    floor_rate = sorted(trail)[int(0.1 * (len(trail) - 1))]
    left = max(0.0, (month_end - now).total_seconds() / 3600.0)
    to_date = float(reading.level)
    act = energy_activity(to_date=to_date, rate=rate, floor_rate=floor_rate, now=now, month_start=month_start,
                          hours_left=left, allowance=cfg.energy_activity_allowance_usd)
    allow = cfg.energy_activity_allowance_usd
    use = month_end_forecast(to_date=to_date, trailing_rate_per_hour=rate, hours_remaining=left)
    floor = to_date + floor_rate * left
    act["bill_forecast_usd"] = round(float(use), 4)
    if allow is not None and allow > 0:
        # The always-on body vs the envelope stays an alarm (Orion's review of PR #4852, round 2, question 2):
        # pricing moved to activity, but "my always-on body alone overruns the envelope" must not go silent.
        # strain_dial lists energy under exogenous_bind while this holds, and price_state adds a warning.
        act["always_on_forecast_usd"] = round(float(floor), 4)
        act["envelope_usd"] = round(float(env), 4)
        act["always_on_over_envelope"] = bool(floor > env)
        # M5: activity against its allowance. Orion's own spending: never exogenous (the body is not in use).
        # The bill clause keeps the report's floor parse (app.physiology_report _FLOOR_RE) working.
        why = (f"activity (spend above my always-on body) ${act['activity_mtd_usd']:.2f} this month, forecast "
               f"${act['activity_forecast_usd']:.2f} by month end at ${act['activity_rate_usd_per_h']:.3f}/h, vs the "
               f"${allow:.0f} activity allowance; whole bill: month to date ${to_date:.2f}, forecast ${_f(use)}; "
               f"the always-on floor alone (${floor_rate:.3f}/h) reaches ${floor:.2f} vs envelope ${_f(env, 0)}")
        return _Ask(act["activity_forecast_usd"], float(allow), False, why, budget_floor=0.05 * float(allow),
                    detail=act)
    bind = bind_with_hysteresis(prev_bind, floor_use=floor, budget=env, rearm_margin=cfg.energy_rearm_frac * env)
    why = (f"month to date ${to_date:.2f}; forecast ${_f(use)} by month end at ${rate:.3f}/h; "
           f"the always-on floor alone (${floor_rate:.3f}/h) reaches ${floor:.2f} vs envelope ${env:.0f}")
    if bind:
        # Wording only (Juniper 2026-10-30): the always-on body is Orion's own body, so this must not
        # read as "not my doing". The price mechanism above is unchanged.
        # Rest is Orion's body at rest (Juniper's lever, Orion's cost); activity is above it.
        elapsed_h = max(0.0, (now - month_start).total_seconds() / 3600.0)
        activity_mtd = max(0.0, to_date - floor_rate * elapsed_h)
        # floor_rate is a ROLLING low: it holds anything left running (sponsored work included),
        # so it is named "my always-on body", not the pinned rest the hosts report uses.
        rest_month = floor_rate * HOURS_PER_MONTH
        reach = (f"more than the ${env:.0f} envelope by itself" if rest_month > env else
                 f"and with this month's spending so far it reaches the ${env:.0f} envelope")
        why = (f"my always-on body (rest plus anything left running) costs about ${rest_month:.0f}/month, {reach}; "
               f"my activity above it adds about ${activity_mtd:.0f} this month "
               f"(pace ${max(0.0, rate - floor_rate) * HOURS_PER_MONTH:.0f}/month); ") + why
    return _Ask(use, env, bind, why, budget_floor=0.05 * env, detail=act)


def energy_activity(*, to_date: float, rate: float, floor_rate: float, now: datetime, month_start: datetime,
                    hours_left: float, allowance: Optional[float]) -> dict[str, float]:
    """Orion's ACTIVITY this month: spend above the always-on body. The body is the p10 of the trailing hourly cost
    (a rolling low: rest plus anything left running), the same split energy_ask's wording uses. Pure.

    activity_mtd = to-date - body rate x hours elapsed (not below 0); forecast = mtd + (trailing rate - body rate) x
    hours left. The needs-not-cost energy need (orion/physiology/needs.py) reads forecast against the allowance."""
    elapsed_h = max(0.0, (now - month_start).total_seconds() / 3600.0)
    mtd = max(0.0, to_date - floor_rate * elapsed_h)
    act_rate = max(0.0, rate - floor_rate)
    out = {"activity_mtd_usd": round(mtd, 4), "activity_rate_usd_per_h": round(act_rate, 6),
           "activity_forecast_usd": round(mtd + act_rate * max(0.0, hours_left), 4),
           "body_rate_usd_per_h": round(floor_rate, 6)}
    if allowance is not None and allowance > 0:
        out["activity_allowance_usd"] = round(float(allowance), 4)
    return out


def lane_ask(reading: PhysiologyConstraintReadingV1, now: datetime, cfg: BudgetConfig, prev_bind: bool) -> _Ask:
    if reading.level is None:
        return _Ask(None, reading.budget, None, f"no lane reading ({reading.no_reading})", no_reading=reading.no_reading)
    if reading.budget is None:
        return _Ask(None, None, None, "seat capacity unread", no_reading="capacity_unread")
    d = reading.detail
    lease = d.get("lease_s")
    use = float(lease) if isinstance(lease, (int, float)) else float(reading.level)
    window_min = float(d.get("window_sec") or 3600.0) / 60.0
    hunger = d.get("deferrable_queued")
    tail = f"; {hunger} deferrable waiting (hunger, not priced)" if isinstance(hunger, int) and hunger else ""
    if reading.budget <= 0.0:
        # A seat with 0 live slots right now (Patch C1 fix: this used to read "a lease still holds
        # it" and clamp as exogenous_bind whenever the trailing hour had any use, which put a
        # swapped-out diffusion seat's own paintings into the price as if the world pushed back).
        if d.get("held_without_live_slot"):
            # A lease is open on a seat the pool says has no slot: the two pool facts disagree, so
            # the seat's capacity is unknown. Unknown is no_reading (price held), never strain.
            return _Ask(None, None, None, f"a lease is open on a seat with 0 live slots (pool state and leases disagree){tail}",
                        no_reading="capacity_inconsistent:open_lease_on_unloaded_seat")
        served = (f"; its {use:.0f} lease-s this window ran while it was loaded (swap seat, unloaded since)"
                  if use > 0.0 else "")
        # Nothing waits on a live slot here and Orion's own use already ran: slack, the price
        # decays. The swap cost (evicting the seat that took the card) is placement's, not this
        # lane's price (design Patch E).
        return _Ask(0.0, 0.0, False, f"seat has no live slot now{served}{tail}")
    lent = d.get("lent_overlap_s")
    lent_s = f", {float(lent):.0f} s of it lent into idle holds" if isinstance(lent, (int, float)) and lent else ""
    why = f"{use:.0f} lease-s asked of {int(d.get('slots') or 0)} slot(s) in {window_min:.0f} min{lent_s}{tail}"
    return _Ask(use, float(reading.budget), False, why)


def juniper_ask(reading: PhysiologyConstraintReadingV1, now: datetime, cfg: BudgetConfig) -> _Ask:
    if reading.level is None:
        return _Ask(None, reading.budget, None, f"no outreach reading ({reading.no_reading})", no_reading=reading.no_reading)
    tz = ZoneInfo(cfg.tz)
    local = now.astimezone(tz)
    # Through UTC: same-tzinfo subtraction is wall-clock and is 1 h off on DST days.
    midnight = datetime(local.year, local.month, local.day, tzinfo=tz).astimezone(timezone.utc)
    elapsed_h = (now.astimezone(timezone.utc) - midnight).total_seconds() / 3600.0
    sent = float(reading.level)
    pace = sent * 24.0 / elapsed_h if elapsed_h >= cfg.juniper_min_elapsed_h else sent
    return _Ask(pace, reading.budget, False,
                f"{sent:.0f} of {_f(reading.budget, 0)} cap-counted messages by {local:%H:%M} local; day-end pace {pace:.1f}")


def juniper_pacing(reading: PhysiologyConstraintReadingV1, now: datetime, cfg: BudgetConfig) -> Optional[dict]:
    """The pacing threshold's inputs and price for this tick, or None (no reading / no cap). Pure.

    ``price_per_msg``: the want-value one more message must beat (``attention_pacing.message_price``).
    ``allowance``: messages the day has budgeted by now. ``rate_per_hour``: how fast the allowance
    grows right now (0 outside the waking day). Choice reads the last two for a held want's relief."""
    from orion.physiology import attention_pacing as ap

    if reading.level is None or not reading.budget or reading.budget <= 0:
        return None
    cap = int(round(float(reading.budget)))
    budget = ap.pace_budget(cap)
    frac = ap.waking_fraction(now, tz=cfg.tz, start_hour=cfg.juniper_waking_start_hour,
                              end_hour=cfg.juniper_waking_end_hour)
    allow = ap.allowance(frac, budget)
    z = ap.pace(float(reading.level), frac, budget)
    span_h = ap.waking_span_hours(now, tz=cfg.tz, start_hour=cfg.juniper_waking_start_hour,
                                  end_hour=cfg.juniper_waking_end_hour)
    rate = (budget - 1) / span_h if 0.0 < frac < 1.0 and span_h > 0 else 0.0
    return {"price_per_msg": ap.message_price(z), "allowance": allow, "pace": z, "rate_per_hour": rate,
            "waking_fraction": frac, "cap": cap, "pace_budget": budget, "span_h": span_h}


def juniper_pacing_price(reading: PhysiologyConstraintReadingV1, pacing: dict) -> PhysiologyPriceV1:
    """The posted attention:juniper price under pacing: psi per message, in want-value per unit of the
    daily cap (the unit every price uses; Choice's charge is price x msgs / cap = psi x msgs). Pure."""
    from orion.physiology import attention_pacing as ap

    cap = float(pacing["cap"])
    sent = float(reading.level or 0.0)
    ahead = sent >= pacing["allowance"]
    why = (f"{sent:.0f} message(s) today against {pacing['allowance']:.1f} budgeted by now (paced to "
           f"{pacing['pace_budget']:.0f}, cap {cap:.0f}); "
           f"pace {pacing['pace']:.2f}; the next message must be worth more than {pacing['price_per_msg']:.3f}")
    return PhysiologyPriceV1(
        value=round(pacing["price_per_msg"] * cap, 6), ceiling=round(ap.VALUE_HIGH * cap, 6),
        ceiling_source="sized", bind_state="binding" if ahead else "slack",
        use=round(sent, 4), budget=round(float(pacing["allowance"]), 4),
        excess=round(sent - float(pacing["allowance"]), 4),
        horizon_sec=round(float(pacing["span_h"]) * 3600.0, 1), why=why[:600])


def claude_ask(reading: PhysiologyConstraintReadingV1) -> _Ask:
    st = reading.state
    if reading.level is None or st not in ("clear", "limited"):
        return _Ask(None, None, None, f"claude limit state {st or 'unknown'} ({reading.no_reading or 'not both kinds read fresh'})",
                    no_reading=reading.no_reading or "state_unknown")
    if st == "limited":
        resets = [f"{k} resets {v}" for k, v in reading.detail.items() if k.endswith("_resets_at")]
        return _Ask(1.0, 0.0, True, "Claude limit reached (resets on its own clock)" + (f"; {', '.join(resets)}" if resets else ""))
    return _Ask(0.0, 0.0, False, "Claude limits clear")


# --- the tick -----------------------------------------------------------------------------------

def _ask_for(reading: PhysiologyConstraintReadingV1, body: BodyInputs, now: datetime, cfg: BudgetConfig,
             prev_bind: bool) -> Optional[_Ask]:
    c = reading.constraint
    if c == HEAT:
        return heat_ask(reading, body, now, cfg, prev_bind)
    if c == ENERGY:
        return energy_ask(reading, body, now, cfg, prev_bind)
    if c.startswith(LANE_PREFIX):
        return lane_ask(reading, now, cfg, prev_bind)
    if c == ATTENTION_JUNIPER:
        return juniper_ask(reading, now, cfg)
    if c == CLAUDE:
        return claude_ask(reading)
    return None   # e.g. the bare "lane" no_reading placeholder: nothing to price


def price_constraint(reading: PhysiologyConstraintReadingV1, ask: _Ask, prev: Mapping[str, Any], now: datetime,
                     tick_sec: float, cfg: BudgetConfig) -> tuple[PhysiologyPriceV1, dict]:
    spec = cfg.spec(reading.constraint)
    ceiling, source = ceiling_for(spec.ceiling)
    params = spec.params(budget_floor=ask.budget_floor).per_tick(tick_sec)
    prev_price = float(prev.get("price") or 0.0)
    if not (math.isfinite(prev_price) and prev_price >= 0.0):
        prev_price = 0.0
    if ask.no_reading is not None or ask.exogenous_bind is None:
        step = step_price(prev_price, use=None, budget=None, exogenous_bind=False, params=params)
    else:
        step = step_price(prev_price, use=ask.use, budget=ask.budget, exogenous_bind=bool(ask.exogenous_bind),
                          params=params)
    now_s = now.timestamp()
    since = ceiling_run_since(prev.get("ceiling_since"), price=step.price, ceiling=ceiling, status=step.status, now=now_s)
    if step.status == NO_READING:
        state = "no_reading"
        since = prev.get("ceiling_since")   # unknown does not end, or start, a run
    elif step.status == EXOGENOUS_BIND:
        state = "exogenous_bind"
    elif is_stuck(since, now=now_s, horizon_sec=spec.horizon_sec):
        state = "stuck_at_ceiling"
    elif step.excess is not None and step.excess > 0:
        state = "binding"
    else:
        state = "slack"
    why = ask.why if ask.no_reading is None else f"{ask.why}; price held at its last value"
    price = PhysiologyPriceV1(
        value=round(step.price, 6), ceiling=ceiling, ceiling_source=source, bind_state=state,
        use=None if ask.use is None else round(float(ask.use), 4),
        budget=None if ask.budget is None else round(float(ask.budget), 4),
        excess=None if step.excess is None else round(step.excess, 4),
        horizon_sec=spec.horizon_sec, why=why[:600])
    bind = bool(ask.exogenous_bind) if ask.exogenous_bind is not None else bool(prev.get("bind"))
    carry = {"price": step.price, "bind": bind, "ceiling_since": since, "at": now.isoformat()}
    return price, carry


# Constraints whose use is Orion spending its OWN budget, not the world pushing back (Patch C1).
# attention:juniper: the level is Orion's own cap-counted outreach against Juniper's daily cap;
# nothing but Orion's own choice draws on it, so a full cap is a budget fact (Appetite / Choice
# still pay its price), never strain. Heat, energy, lanes and claude are not here: the room, the
# always-on floor, Juniper's turns, perception and Claude's own clock all draw on them too.
SELF_SPENT_CONSTRAINTS = frozenset({ATTENTION_JUNIPER})
# How long the energy_price_rebased warning repeats after a pricing-rule change (one hour of ticks), so the trace
# survives a lost row.
REBASE_WARN_SEC = 3600.0
# How long the re-base records stay in the carry after the warning stops (Orion's review round 2, point 4): a later
# accepted row's carry can still say when the rule changed. At most REBASE_KEEP_N records (newest kept).
REBASE_KEEP_SEC = 7 * 86400.0
REBASE_KEEP_N = 8


def _rebase_records(prev: Mapping) -> list[dict]:
    """The carried re-base records, valid ones only, oldest first. Reads the list key ``rebases`` and the
    single-record ``rebased`` key an older build of this branch wrote."""
    raw = prev.get("rebases")
    items = list(raw) if isinstance(raw, list) else []
    if isinstance(prev.get("rebased"), Mapping):
        items.append(prev["rebased"])
    out = []
    for rec in items:
        if (isinstance(rec, Mapping) and isinstance(rec.get("from"), str) and isinstance(rec.get("to"), str)
                and _parse_dt(rec.get("at")) is not None):
            out.append({"from": rec["from"], "to": rec["to"], "at": rec["at"]})
    return out


def _live_rebase_records(prev: Mapping, now: datetime) -> list[dict]:
    """The carried re-base records not older than REBASE_KEEP_SEC, newest REBASE_KEEP_N."""
    live = [rec for rec in _rebase_records(prev) if (now - _parse_dt(rec["at"])).total_seconds() <= REBASE_KEEP_SEC]
    return live[-REBASE_KEEP_N:]


def strain_dial(constraints: list[PhysiologyConstraintReadingV1]) -> PhysiologyStrainV1:
    """Organ 5: the largest live price / its ceiling, and which constraint. exogenous_bind,
    no_reading and self-spent constraints are listed apart and do not move the dial. A pure
    function of the stored prices, so it can be recomputed from any physiology_state row."""
    exo, stuck, none_, self_ = [], [], [], []
    best: Optional[tuple[float, str, PhysiologyPriceV1]] = None
    for c in constraints:
        p = c.price
        if p is None:
            if c.no_reading is not None:
                none_.append(c.constraint)   # e.g. the bare "lane" placeholder: unknown, never calm
            continue
        if c.constraint in SELF_SPENT_CONSTRAINTS or (
                c.constraint == ENERGY and "activity_allowance_usd" in c.detail and p.bind_state != "no_reading"):
            # Energy priced against the activity allowance (M5) is Orion's own spending too.
            # Strain is the world pushing back; Orion filling its own budget is hunger's business.
            # ONE list, never both (Orion's review of PR #4852, round 3, question 2): while the always-on body
            # alone overruns the envelope, energy is out of Orion's hands (exogenous_bind, the alarm where it
            # always was); otherwise it is Orion's own spending (self_spent). Neither moves the dial.
            if c.constraint == ENERGY and c.detail.get("always_on_over_envelope") is True:
                exo.append(c.constraint)
            else:
                self_.append(c.constraint)
            continue
        if p.bind_state == "exogenous_bind":
            exo.append(c.constraint)
            continue
        if p.bind_state == "no_reading":
            none_.append(c.constraint)
            continue
        if p.bind_state == "stuck_at_ceiling":
            stuck.append(c.constraint)
        ratio = min(1.0, max(0.0, p.value / p.ceiling))
        if best is None or ratio > best[0]:
            best = (ratio, c.constraint, p)
    if best is None:
        return PhysiologyStrainV1(value=None, constraint=None, exogenous_bind=exo, stuck=stuck, no_reading=none_,
                                  self_spent=self_, why="no constraint priced live")
    ratio, name, p = best
    why = (f"strain {ratio:.2f}: {name} at {p.value:.3f} of a {p.ceiling_source} ceiling {p.ceiling:g} ({p.bind_state})"
           if ratio > 0 else "strain 0: every live constraint is slack")
    if exo:
        why += f"; out of my hands: {', '.join(exo)}"
    if self_:
        why += f"; my own spending, not strain: {', '.join(self_)}"
    return PhysiologyStrainV1(value=round(ratio, 6), constraint=name if ratio > 0 else None, exogenous_bind=exo,
                              stuck=stuck, no_reading=none_, self_spent=self_, why=why)


def price_state(state: PhysiologyStateV1, body: BodyInputs, carry: Optional[Mapping[str, Any]], now: datetime,
                cfg: BudgetConfig) -> tuple[PhysiologyStateV1, dict]:
    """One Budget tick. Returns the state with a price on every priceable reading and the strain
    dial, plus the carry for the next tick ({constraint: {price, bind, ceiling_since, at}})."""
    carry = dict(carry or {})
    # Start from the last carry: a constraint absent this tick (a lane with no reading) keeps its
    # price, bind flag and ceiling run instead of restarting at 0. Entries unseen for a day expire,
    # except their re-base records: those keep their own REBASE_KEEP_SEC clock in a records-only stub
    # (Orion's review round 3, point 3: a day without energy ticks must not erase when the rule changed).
    out_carry: dict = {}
    for name, prev in carry.items():
        at = _parse_dt((prev or {}).get("at"))
        if at is not None and 0 <= (now - at).total_seconds() <= cfg.carry_keep_sec:
            out_carry[name] = prev
        elif isinstance(prev, Mapping):
            live = _live_rebase_records(prev, now)
            if live:
                out_carry[name] = {"rebases": live}
    readings: list[PhysiologyConstraintReadingV1] = []
    warnings = list(state.warnings)
    for r in state.constraints:
        prev = carry.get(r.constraint) or {}
        rule = None
        if r.constraint == ENERGY:
            # Which rule set this price: a carried price from the other rule means nothing here, so re-base to a
            # fresh start (round 2, question 1: the envelope rule's exogenous 1.0 must not be charged as an
            # activity price for the hours it takes to decay). A carry with no rule key is the envelope rule.
            allow = cfg.energy_activity_allowance_usd
            rule = "activity" if allow is not None and allow > 0 else "envelope"
            rebases = _rebase_records(prev)                 # absent or malformed records: dropped, no warning
            if _parse_dt(prev.get("at")) is None:
                prev = {}                                   # a records-only stub: no price to re-base
            flipped = bool(prev) and (prev.get("rule") or "envelope") != rule
            if flipped:
                rebases.append({"from": prev.get("rule") or "envelope", "to": rule, "at": now.isoformat()})
                prev = {}
            # Each re-base warns on every tick for REBASE_WARN_SEC, from the carry, so one lost physiology_state
            # row cannot erase the only trace of it (issue #4892: the re-base tick's row was refused by a
            # not-yet-redeployed sql-writer). The records stay REBASE_KEEP_SEC, so two flips in a day are both
            # recoverable and a writer out of step for more than an hour still finds them in the carry.
            kept = []
            for rec in rebases:
                age = (now - _parse_dt(rec["at"])).total_seconds()
                if age > REBASE_KEEP_SEC:
                    continue
                kept.append(rec)
                if 0 <= age <= REBASE_WARN_SEC:
                    # The re-base time is in the text, so ~30 repeats read as ONE re-base, not 30.
                    warnings.append(f"energy_price_rebased:{rec['from']}->{rec['to']}@{rec['at']}")
                # age < 0 (the clock stepped back): keep the record, skip the warning this tick.
            rebases = kept[-REBASE_KEEP_N:]
        ask = _ask_for(r, body, now, cfg, bool(prev.get("bind")))
        if ask is None:
            if rule is not None and (flipped or rebases):
                # No price this tick: still carry the records. After a flip, drop the old rule's price too,
                # so the next tick does not re-base it again.
                base = {} if flipped else dict(out_carry.get(r.constraint) or {})
                base.pop("rebased", None)
                out_carry[r.constraint] = {**base, **({"rebases": rebases} if rebases else {})}
            readings.append(r)
            continue
        prev_at = _parse_dt(prev.get("at"))
        tick = (now - prev_at).total_seconds() if prev_at is not None else cfg.nominal_tick_sec
        tick = min(max(tick, 1.0), cfg.max_tick_sec)
        price, out_carry[r.constraint] = price_constraint(r, ask, prev, now, tick, cfg)
        if rule is not None:
            out_carry[r.constraint] = {**out_carry[r.constraint], "rule": rule,
                                       **({"rebases": rebases} if rebases else {})}
        update: dict = {}
        if r.constraint == ATTENTION_JUNIPER:
            pacing = juniper_pacing(r, now, cfg)
            if pacing is not None:
                update["detail"] = {**r.detail, **{f"pacing_{k}": round(float(v), 6) for k, v in pacing.items()},
                                    "pacing_mode": cfg.juniper_pacing}
                if cfg.juniper_pacing == "on":
                    price = juniper_pacing_price(r, pacing)
        if r.constraint == ENERGY and ask.detail:
            update["detail"] = {**r.detail, **{k: v for k, v in ask.detail.items()}}
            if ask.detail.get("always_on_over_envelope") is True:
                warnings.append("energy_always_on_over_envelope")
        if price.bind_state == "stuck_at_ceiling":
            warnings.append(f"price_stuck_at_ceiling:{r.constraint}")
        readings.append(r.model_copy(update={"price": price, **update}))
    if cfg.heat_config is not None:
        for host, e in sorted(cfg.heat_config.hosts.items()):
            left = cfg.heat_max_age_days - (now - e.fitted_at).total_seconds() / 86400.0
            if left <= 0:
                warnings.append(f"heat_sensitivity_stale:{host}")
            elif left <= cfg.heat_stale_warn_days:
                warnings.append(f"heat_sensitivity_stale_in_days:{host}:{left:.1f}")
    priced = state.model_copy(update={"constraints": readings, "warnings": warnings})
    return priced.model_copy(update={"strain": strain_dial(readings)}), out_carry


__all__ = [
    "BudgetConfig",
    "DEFAULT_SPECS",
    "PriceSpec",
    "REBASE_KEEP_N",
    "REBASE_KEEP_SEC",
    "REBASE_WARN_SEC",
    "SELF_SPENT_CONSTRAINTS",
    "energy_activity",
    "energy_ask",
    "heat_ask",
    "juniper_ask",
    "juniper_pacing",
    "juniper_pacing_price",
    "lane_ask",
    "claude_ask",
    "price_constraint",
    "price_state",
    "strain_dial",
]
