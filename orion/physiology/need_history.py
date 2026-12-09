"""Need history for the relief learner (needs-not-cost Patch 3): need series from stored rows. Pure: no I/O.

Replay first (design M3: "needs are reconstructable from stored inputs"), then live. Each need's series comes from,
in order of preference:

1. **stored**: physiology_state.needs (Patch 1), the deficit as it was computed live. Exact.
2. **reconstructed** from the stored inputs with the SAME functions the live tick uses:
   * heat: physiology_state's heat reading (cabinet C vs its soft line) -> needs.heat_need. Exact.
   * energy: the energy reading's activity numbers when stored (Patch 2), else hourly from orion_energy_hourly +
     energy_cost_accrued through budget.energy_activity -> needs.energy_need's rule. Same math, hourly grain.
   * connection: chat_history_log (hub_orion prompts) -> hunger.connection_drive -> needs.connection_deficit. Exact
     up to the 15-min grid.
   * surprise: temporal_self_event outcome surprisals >= ln 10 that no model cite had used by then (experience_use
     cited_at) -> hunger.surprise_drive. The live read's filters are applied in SQL (app.relief_store).
3. **not reconstructed**: horizon (Prime's concern clocks live only in Redis ``orion:prime:state``; no history is
   stored) and learning (orion-prediction computes learning progress on read; no daily history is stored). These
   two come only from stored rows, so they enter the learner once Patch 1 has written them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.physiology import needs as nd
from orion.physiology.body import EnergyHour, EnergyPrice, priced_hours
from orion.physiology.budget import energy_activity
from orion.physiology.relief import GRID_SEC, NeedSeries
from orion.prime import hunger as hg
from orion.schemas.physiology import NEED_IDS, PhysiologyConstraintReadingV1

BINDING_STATES = frozenset({"binding", "exogenous_bind", "stuck_at_ceiling"})
TICK_MATCH_SEC = 600.0
JUNIPER_LOOKBACK = timedelta(days=30)
SURPRISE_LOOKBACK = timedelta(hours=24)
ENERGY_TRAILING_HOURS = 168
ENERGY_MIN_HOURS = 24


@dataclass(frozen=True)
class Tick:
    """One physiology_state row, the parts the learner reads."""

    at: datetime
    heat: Optional[Mapping[str, Any]] = None        # the heat reading (constraint dict)
    energy: Optional[Mapping[str, Any]] = None      # the energy reading (constraint dict)
    lanes: Optional[Mapping[str, str]] = None       # "lane:<role>" -> price bind_state
    needs: Optional[Mapping[str, Any]] = None       # PhysiologyNeedsV1 as stored, or None


def _reading(c: Optional[Mapping[str, Any]]) -> Optional[PhysiologyConstraintReadingV1]:
    if not isinstance(c, Mapping):
        return None
    try:
        return PhysiologyConstraintReadingV1.model_validate(c)
    except Exception:  # noqa: BLE001 -- a malformed stored reading is no reading
        return None


def stored_series(ticks: Sequence[Tick]) -> dict[str, list[tuple[datetime, float]]]:
    out: dict[str, list[tuple[datetime, float]]] = {n: [] for n in NEED_IDS}
    for t in ticks:
        for n in (t.needs or {}).get("needs") or []:
            if not isinstance(n, Mapping):
                continue
            d = n.get("deficit")
            if n.get("need") in out and isinstance(d, (int, float)) and math.isfinite(d):
                out[n["need"]].append((t.at, float(d)))
    return out


def heat_series(ticks: Sequence[Tick]) -> list[tuple[datetime, float]]:
    out = []
    for t in ticks:
        n = nd.heat_need(_reading(t.heat))
        if n.deficit is not None:
            out.append((t.at, n.deficit))
    return out


def energy_series_from_ticks(ticks: Sequence[Tick]) -> list[tuple[datetime, float]]:
    out = []
    for t in ticks:
        n = nd.energy_need(_reading(t.energy))
        if n.deficit is not None:
            out.append((t.at, n.deficit))
    return out


def _month_start(t: datetime, tz: ZoneInfo) -> datetime:
    loc = t.astimezone(tz)
    return datetime(loc.year, loc.month, 1, tzinfo=tz).astimezone(timezone.utc)


def energy_series_from_hours(hours: Sequence[EnergyHour], prices: Sequence[EnergyPrice], *, start: datetime,
                             end: datetime, allowance: float, tz: ZoneInfo) -> list[tuple[datetime, float]]:
    """Hourly energy deficits reconstructed the way budget.energy_ask computes them (complete hours of the local
    month, trailing 168 h mean and p10 rate), through budget.energy_activity and the energy need's rule."""
    if allowance <= 0:
        return []
    priced = [(h.hour_start, h.kwh * rate) for h, rate, _how in priced_hours(hours, prices) if rate is not None]
    priced.sort()
    out = []
    t = start.replace(minute=0, second=0, microsecond=0)
    while t <= end:
        m0 = _month_start(t, tz)
        loc = t.astimezone(tz)
        m1 = datetime(loc.year + (loc.month == 12), loc.month % 12 + 1, 1, tzinfo=tz).astimezone(timezone.utc)
        usd = [u for hs, u in priced if m0 <= hs and (t - hs).total_seconds() >= 3600.0]
        if len(usd) >= ENERGY_MIN_HOURS:
            trail = usd[-ENERGY_TRAILING_HOURS:]
            rate = sum(trail) / len(trail)
            floor = sorted(trail)[int(0.1 * (len(trail) - 1))]
            act = energy_activity(to_date=sum(usd), rate=rate, floor_rate=floor, now=t, month_start=m0,
                                  hours_left=max(0.0, (m1 - t).total_seconds() / 3600.0), allowance=allowance)
            fc = act["activity_forecast_usd"]
            out.append((t, min(1.0, max(0.0, (fc - allowance) / allowance))))
        t += timedelta(hours=1)
    return out


def _grid(start: datetime, end: datetime, step_sec: float) -> list[datetime]:
    out, t = [], start
    while t <= end:
        out.append(t)
        t += timedelta(seconds=step_sec)
    return out


def connection_series(message_times: Sequence[datetime], *, start: datetime, end: datetime,
                      grid_sec: float = GRID_SEC) -> list[tuple[datetime, float]]:
    times = sorted(message_times)
    out = []
    import bisect
    for t in _grid(start, end, grid_sec):
        lo = bisect.bisect_left(times, t - JUNIPER_LOOKBACK)
        hi = bisect.bisect_right(times, t)
        p = hg.connection_drive(times[lo:hi], t)
        if p is not None:
            out.append((t, nd.connection_deficit(p)))
    return out


def surprise_series(rows: Sequence[Mapping[str, Any]], *, start: datetime, end: datetime,
                    grid_sec: float = GRID_SEC) -> list[tuple[datetime, float]]:
    """rows: (occurred_at, surprise_nats, first_used_at or None), already filtered as the live hunger read."""
    rs = sorted(((r["occurred_at"], float(r["surprise_nats"]), r.get("first_used_at")) for r in rows),
                key=lambda x: x[0])
    out = []
    for t in _grid(start, end, grid_sec):
        top = 0.0
        for at, s, used in rs:
            if at > t:
                break
            if at <= t - SURPRISE_LOOKBACK or (used is not None and used <= t):
                continue
            top = max(top, hg.surprise_drive(s))
        out.append((t, top))
    return out


def build_series(*, ticks: Sequence[Tick], start: datetime, end: datetime, tz: ZoneInfo,
                 energy_hours: Sequence[EnergyHour] = (), energy_prices: Sequence[EnergyPrice] = (),
                 allowance: Optional[float] = None, message_times: Optional[Sequence[datetime]] = None,
                 surprise_rows: Optional[Sequence[Mapping[str, Any]]] = None,
                 grid_sec: float = GRID_SEC) -> tuple[dict[str, NeedSeries], dict[str, str]]:
    """(need -> series, need -> where it came from). A need with no series is absent from the first map and says
    why in the second (never a series of zeros)."""
    stored = stored_series(ticks)
    first_stored = {n: (v[0][0] if v else None) for n, v in stored.items()}
    series: dict[str, list[tuple[datetime, float]]] = {}
    source: dict[str, str] = {}

    def merge(need: str, rebuilt: list[tuple[datetime, float]], how: str) -> None:
        # Stored rows win from their first timestamp on; the reconstruction fills the time before it.
        cut = first_stored[need]
        pts = [p for p in rebuilt if cut is None or p[0] < cut] + stored[need]
        if pts:
            series[need] = pts
            source[need] = how if cut is None else f"{how}+stored_from:{cut.isoformat()}"
        else:
            source[need] = f"none:{how}"

    merge("heat", heat_series(ticks), "reconstructed:physiology_state.heat")
    from_ticks = energy_series_from_ticks(ticks)
    from_hours = (energy_series_from_hours(energy_hours, energy_prices, start=start, end=end, allowance=allowance, tz=tz)
                  if allowance and energy_hours else [])
    tick_first = from_ticks[0][0] if from_ticks else None
    energy = [p for p in from_hours if tick_first is None or p[0] < tick_first] + from_ticks
    merge("energy", energy, "reconstructed:orion_energy_hourly" + ("+tick_activity" if from_ticks else ""))
    if message_times is not None:
        merge("connection", connection_series(message_times, start=start, end=end, grid_sec=grid_sec),
              "reconstructed:chat_history_log")
    else:
        merge("connection", [], "unread:chat_history_log")
    if surprise_rows is not None:
        merge("surprise", surprise_series(surprise_rows, start=start, end=end, grid_sec=grid_sec),
              "reconstructed:temporal_self_event")
    else:
        merge("surprise", [], "unread:temporal_self_event")
    merge("horizon", [], "not_reconstructed:prime_concern_clocks_live_only_in_redis")
    merge("learning", [], "not_reconstructed:learning_progress_has_no_stored_history")
    out = {n: NeedSeries.of(n, pts, max_gap_sec=(2 * 3600.0 if n != "energy" else 3 * 3600.0))
           for n, pts in series.items()}
    return out, source


def bind_lookup(ticks: Sequence[Tick], family_lanes: Mapping[str, Sequence[str]]):
    """bind_of(family, t): "binding" when any of the family's lanes was binding at the newest tick at or before t
    (within 10 min), "slack" otherwise; "no_lane" for a family with no lane; "unknown" with no tick."""
    import bisect

    ts = [t.at for t in ticks]

    def bind_of(family: str, t: datetime) -> str:
        lanes = list(family_lanes.get(family) or [])
        if not lanes:
            return "no_lane"
        i = bisect.bisect_right(ts, t) - 1
        if i < 0 or (t - ts[i]).total_seconds() > TICK_MATCH_SEC:
            return "unknown"
        states = ticks[i].lanes or {}
        return "binding" if any(states.get(f"lane:{ln}") in BINDING_STATES for ln in lanes) else "slack"

    return bind_of


__all__ = ["Tick", "bind_lookup", "build_series", "connection_series", "energy_series_from_hours",
           "heat_series", "stored_series", "surprise_series"]
