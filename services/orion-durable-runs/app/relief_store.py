"""The relief learner's reads and its one write (needs-not-cost drive design, Patch 3: M3, SHADOW).

Pure math: orion/physiology/relief.py (the estimator) and orion/physiology/need_history.py (need series from stored
rows). This module only fetches, on the service's psycopg pool (or any object with an async ``connection()``, so the
replay eval runs the SAME reads on a read-only connection to live Postgres):

* physiology_state: heat and energy readings, every lane's price bind state, and the stored need vector
  (``to_jsonb(p)->'needs'``, so the read works before the needs column exists);
* grammar_acts: every close in the window (actor, closed_at, horizon_sec);
* orion_energy_hourly + energy_cost_accrued (physiology_store's own SQL), for energy before Patch 2's numbers;
* chat_history_log (the hunger read's own SQL), for connection;
* temporal_self_event + experience_use, for surprise: the live hunger read's own filters, plus when the first model
  cite used each row.

Write: one batch of rows per run into ``physiology_need_relief`` (manual_migration_physiology_need_relief_v1.sql).
Nothing decides from it yet (Patch 4).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.physiology.body import EnergyHour, EnergyPrice
from orion.physiology.need_history import Tick, bind_lookup, build_series
from orion.physiology.relief import ActClose, ReliefEstimate, estimate_relief, untested_rows
from orion.prime.hunger import OUTCOME_SURPRISAL_KINDS, SENTINEL_COUNTS_SQL, SURPRISE_BAR_NATS
from orion.schemas.temporal_self import sql_model_cite

logger = logging.getLogger("orion-durable-runs.relief_store")

WINDOW = timedelta(days=30)
RETRY_AFTER_ERROR_SEC = 3600.0   # a failed run retries in an hour, not a whole interval later
STATEMENT_TIMEOUT = "120s"
READ_BATCH = 200   # rows decoded before the main loop gets a turn

TICKS_SQL = """
SELECT p.generated_at,
       (SELECT c FROM jsonb_array_elements(p.constraints) c WHERE c->>'constraint' = 'heat' LIMIT 1) AS heat,
       (SELECT c FROM jsonb_array_elements(p.constraints) c WHERE c->>'constraint' = 'energy' LIMIT 1) AS energy,
       (SELECT jsonb_object_agg(c->>'constraint', c->'price'->>'bind_state')
          FROM jsonb_array_elements(p.constraints) c WHERE c->>'constraint' LIKE 'lane:%%') AS lanes,
       to_jsonb(p) -> 'needs' AS needs
  FROM physiology_state p
 WHERE p.generated_at >= %(lo)s AND p.generated_at <= %(hi)s
 ORDER BY p.generated_at
"""
CLOSES_SQL = """
SELECT actor, closed_at, horizon_sec FROM grammar_acts
 WHERE closed_at >= %(lo)s AND closed_at <= %(hi)s
"""
ENERGY_HOURS_SQL = (
    "SELECT hour_start, SUM(kwh) AS kwh FROM orion_energy_hourly "
    "WHERE hour_start >= %(since)s AND hour_start <= %(hi)s GROUP BY hour_start ORDER BY hour_start"
)
JUNIPER_SQL = """
SELECT created_at AT TIME ZONE 'UTC' AS at
  FROM chat_history_log
 WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> ''
   AND created_at >= (%(lo)s::timestamptz AT TIME ZONE 'UTC') AND created_at <= (%(hi)s::timestamptz AT TIME ZONE 'UTC')
 ORDER BY created_at
"""
# The live hunger read's filters (app.temporal_self_store HUNGER_SURPRISES_SQL), over the whole window, with when the
# first model cite used each row (a used surprise stops being a need from then on).
SURPRISE_SQL = f"""
SELECT e.occurred_at, e.surprise_nats,
       (SELECT min(u.cited_at) FROM experience_use u WHERE u.event_id = e.event_id
          AND {sql_model_cite("u.citing_ref")}) AS first_used_at
  FROM temporal_self_event e
 WHERE e.occurred_at > %(lo)s AND e.occurred_at <= %(hi)s AND e.surprise_nats >= %(bar)s
   AND e.source_kind <> ALL(%(own)s) AND e.source_kind = ANY(%(registered)s)
   AND (e.source_kind = ANY(%(outcome_kinds)s) OR coalesce(e.payload_json->>'surprise_kind', '') = 'surprisal')
   AND NOT (e.source_kind = 'action_outcome' AND coalesce(e.payload_json->>'dispatch_kind', '') = 'act:infer'
            AND coalesce(e.payload_json->>'target_id', '') = 'prime')
   AND NOT (e.source_kind = 'action_outcome'
            AND (coalesce(e.payload_json->>'signal_id', '') = 'output_used'
                 OR (coalesce(e.payload_json->>'dispatch_kind', '') LIKE 'act:%%'
                     AND coalesce(e.payload_json->>'signal_id', '') = '')))
   AND {SENTINEL_COUNTS_SQL}
 ORDER BY e.occurred_at
"""
INSERT_SQL = """
INSERT INTO physiology_need_relief (computed_at, family, need, r, mean_drop, n, se, p_value, bh_pass, learned,
                                    horizon_sec, unmatched, n_controls, closes, status, max_episodes, learnable,
                                    act_horizon_sec, window_start, window_end, need_source)
VALUES (%(computed_at)s, %(family)s, %(need)s, %(r)s, %(mean_drop)s, %(n)s, %(se)s, %(p_value)s, %(bh_pass)s,
        %(learned)s, %(horizon_sec)s, %(unmatched)s, %(n_controls)s, %(closes)s, %(status)s, %(max_episodes)s,
        %(learnable)s, %(act_horizon_sec)s, %(window_start)s, %(window_end)s, %(need_source)s)
ON CONFLICT (computed_at, family, need) DO NOTHING
"""
LAST_RUN_SQL = "SELECT max(computed_at) AS at FROM physiology_need_relief"
LATEST_SQL = """
SELECT * FROM physiology_need_relief
 WHERE computed_at = (SELECT max(computed_at) FROM physiology_need_relief)
 ORDER BY bh_pass DESC, p_value, family, need
"""


def _utc(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)


async def _rows(conn: Any, sql: str, args: Mapping[str, Any]) -> list[dict]:
    """Every row, decoded READ_BATCH at a time. One fetchall() over 30 days of physiology_state decoded ~20,000 JSON
    rows in a single step and held the main loop for up to 2.2 s (issue #5219). The rows are already in this process
    when execute() returns, so fetchmany() never waits by itself: the sleep(0) is what lets the loop run."""
    cur = await conn.execute(sql, dict(args))
    out: list[dict] = []
    while batch := await cur.fetchmany(READ_BATCH):
        out.extend(dict(r) for r in batch)
        await asyncio.sleep(0)
    return out


async def read_inputs(pool: Any, *, lo: datetime, hi: datetime, own_kinds: Sequence[str],
                      registered_kinds: Sequence[str], sentinel_road: bool = False) -> dict[str, Any]:
    """Every stored input the learner reads, in one read-only transaction. Raises on a failed read."""
    from app.physiology_store import ENERGY_PRICES_SQL, PRICE_SEED_LOOKBACK

    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
            ticks = await _rows(conn, TICKS_SQL, {"lo": lo, "hi": hi})
            closes = await _rows(conn, CLOSES_SQL, {"lo": lo, "hi": hi})
            # Energy: the month of the window start, plus the trailing week the hourly rate reads.
            since = lo - timedelta(days=40)
            hours = await _rows(conn, ENERGY_HOURS_SQL, {"since": since, "hi": hi})
            prices = await _rows(conn, ENERGY_PRICES_SQL, {"since": since - PRICE_SEED_LOOKBACK})
            msgs = await _rows(conn, JUNIPER_SQL, {"lo": lo - timedelta(days=30), "hi": hi})
            surprises = await _rows(conn, SURPRISE_SQL, {
                "lo": lo - timedelta(hours=24), "hi": hi, "bar": SURPRISE_BAR_NATS, "own": sorted(own_kinds),
                "registered": sorted(registered_kinds), "outcome_kinds": sorted(OUTCOME_SURPRISAL_KINDS),
                "sentinel_road": bool(sentinel_road)})
    return {"ticks": ticks, "closes": closes, "hours": hours, "prices": prices, "msgs": msgs, "surprises": surprises}


def compute(inputs: Mapping[str, Any], *, lo: datetime, hi: datetime, tz: ZoneInfo, allowance: Optional[float],
            family_lanes: Mapping[str, Sequence[str]], families: Optional[Sequence[str]] = None
            ) -> tuple[list[ReliefEstimate], dict[str, str], dict[str, int]]:
    """Pure fold of ``read_inputs``: (estimates, need -> series source, sample counts)."""
    ticks = [Tick(at=_utc(r["generated_at"]), heat=r.get("heat"), energy=r.get("energy"), lanes=r.get("lanes"),
                  needs=r.get("needs")) for r in inputs["ticks"]]
    hours = [EnergyHour(_utc(r["hour_start"]), float(r["kwh"])) for r in inputs["hours"] if r.get("kwh") is not None]
    prices = []
    for r in inputs["prices"]:
        rate = r.get("marginal_usd_per_kwh")
        rate = r.get("marginal_unweighted") if rate is None else rate
        if rate is not None:
            prices.append(EnergyPrice(_utc(r["hour_start"]), float(rate)))
    series, source = build_series(
        ticks=ticks, start=lo, end=hi, tz=tz, energy_hours=hours, energy_prices=prices, allowance=allowance,
        message_times=[_utc(r["at"]) for r in inputs["msgs"]],
        surprise_rows=[{"occurred_at": _utc(r["occurred_at"]), "surprise_nats": r["surprise_nats"],
                        "first_used_at": _utc(r.get("first_used_at"))} for r in inputs["surprises"]])
    closes = [ActClose(str(r["actor"]), _utc(r["closed_at"]),
                       float(r["horizon_sec"]) if r.get("horizon_sec") is not None else None)
              for r in inputs["closes"] if r.get("closed_at") is not None and r.get("actor")]
    # Every configured family gets a row (a family that never acted reads no_closes, not absent), plus any actor
    # that closed acts without a families.yaml entry.
    fams = sorted(set(families if families is not None else family_lanes) | {c.family for c in closes})
    est = estimate_relief(series, closes, bind_of=bind_lookup(ticks, family_lanes), start=lo, end=hi, tz=tz,
                          families=fams)
    est += untested_rows(fams, [n for n, s in source.items() if s.startswith("none:")])
    counts = {"ticks": len(ticks), "closes": len(closes), "energy_hours": len(hours), "juniper_msgs": len(inputs["msgs"]),
              "surprise_rows": len(inputs["surprises"]), **{f"samples_{n}": len(s.times) for n, s in series.items()}}
    return est, source, counts


def rows_for(estimates: Sequence[ReliefEstimate], source: Mapping[str, str], *, computed_at: datetime,
             lo: datetime, hi: datetime) -> list[dict]:
    out = []
    for e in estimates:
        d = asdict(e)
        d.update(computed_at=computed_at, window_start=lo, window_end=hi, need_source=source.get(e.need, "")[:200])
        out.append(d)
    return out


async def write_rows(pool: Any, rows: Sequence[Mapping[str, Any]]) -> int:
    if not rows:
        return 0
    async with pool.connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.executemany(INSERT_SQL, [dict(r) for r in rows])
    return len(rows)


async def read_latest(pool: Any) -> list[dict]:
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SET LOCAL statement_timeout = '10s'")
            return await _rows(conn, LATEST_SQL, {})


class ReliefLoop:
    """Once per interval: read the last 30 days, learn relief, write one batch (SHADOW: nothing reads it to decide)."""

    def __init__(self, *, pool_getter, families_getter, tz: str, allowance: Optional[float],
                 interval_sec: float = 86400.0, own_kinds: Sequence[str] = (), registered_kinds: Sequence[str] = (),
                 sentinel_road: bool = False):
        self._pool_getter = pool_getter
        self._families_getter = families_getter
        self._tz = ZoneInfo(tz)
        self._allowance = allowance
        self._interval = interval_sec
        self._own = list(own_kinds)
        self._registered = list(registered_kinds)
        self._sentinel_road = sentinel_road
        self.last: dict[str, Any] = {"at": None, "rows": 0, "survivors": 0, "error": None, "source": {}}

    async def run_once(self, now: Optional[datetime] = None) -> dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        lo = now - WINDOW
        fams = self._families_getter()
        lanes = {f: list(c.lanes) for f, c in fams.families.items()} if fams is not None else {}
        inputs = await read_inputs(self._pool_getter(), lo=lo, hi=now, own_kinds=self._own,
                                   registered_kinds=self._registered, sentinel_road=self._sentinel_road)
        est, source, counts = await asyncio.to_thread(compute, inputs, lo=lo, hi=now, tz=self._tz,
                                                      allowance=self._allowance, family_lanes=lanes)
        n = await write_rows(self._pool_getter(), rows_for(est, source, computed_at=now, lo=lo, hi=now))
        surv = sum(1 for e in est if e.bh_pass)
        self.last = {"at": now.isoformat(), "rows": n, "survivors": surv, "error": None, "source": source,
                     "counts": counts}
        logger.info("physiology_relief rows=%d survivors=%d tests=%d counts=%s sources=%s", n, surv, len(est),
                    counts, source)
        return self.last

    async def _wait_for_due(self, stop: asyncio.Event) -> None:
        """A restart does not recompute a batch written less than one interval ago: wait for the rest of it."""
        try:
            async with self._pool_getter().connection() as conn:
                row = await (await conn.execute(LAST_RUN_SQL)).fetchone()
            last = _utc((row or {}).get("at"))
        except Exception:  # noqa: BLE001 -- unknown: run now (the table may not exist yet; the write then says so)
            logger.warning("physiology_relief_last_run_unread", exc_info=True)
            return
        if last is None:
            return
        left = self._interval - (datetime.now(timezone.utc) - last).total_seconds()
        if left > 0:
            self.last = {**self.last, "at": last.isoformat()}
            try:
                await asyncio.wait_for(stop.wait(), timeout=left)
            except asyncio.TimeoutError:
                pass

    async def run_forever(self, stop: asyncio.Event) -> None:
        await self._wait_for_due(stop)
        while not stop.is_set():
            wait = self._interval
            try:
                await self.run_once()
            except Exception as exc:  # noqa: BLE001 -- the learner never takes the service down
                self.last = {**self.last, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                logger.warning("physiology_relief_failed", exc_info=True)
                wait = min(self._interval, RETRY_AFTER_ERROR_SEC)
            try:
                await asyncio.wait_for(stop.wait(), timeout=wait)
            except asyncio.TimeoutError:
                pass


__all__ = ["ReliefLoop", "compute", "read_inputs", "read_latest", "rows_for", "write_rows"]
