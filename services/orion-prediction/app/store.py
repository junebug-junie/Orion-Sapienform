"""Reads telemetry, owns the prediction_* tables. Sync psycopg (called via asyncio.to_thread).

orion_biometrics_summary.timestamp is VARCHAR ('YYYY-MM-DD HH:MM:SS.ffffff+00'), indexed with node:
filtered as a string on that prefix, parsed as timestamptz (same approach as orion-hardware-watch).
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from orion.grammar.promise_acts import SHADOW_ACT_SIGNALS_SQL

from app.series import CLOSET_ENV_KEYS, OFFICE_ENV_KEYS, SeriesSpec

# Event tables the event_pair estimator may read (read-only), keyed by selector ``source``.
# Each entry: (table, timestamp column, event-type column, stream column). Add a table here and to
# EventSelector.source in app/main.py; nothing else changes.
EVENT_SOURCES = {
    "vision_events": ("vision_events", "created_at", "event_type", "stream_id"),
}
EVENT_READ_TIMEOUT_MS = 10_000
# office_env_sample and closet_env_sample are written by orion-sql-writer: read them read-only, bounded
# like the event tables (one timeout for both).
OFFICE_ENV_READ_TIMEOUT_MS = 10_000

_KEY = re.compile(r"^[a-z0-9_]{1,40}$")
TABLES = {
    "prediction_model_run": ("run_id", "selection_id", "kind", "assignment", "residual_paths"),
    "prediction_forecast": ("forecast_id", "role", "quantiles", "score_status", "in_80", "interval_source"),
    "prediction_experiment": ("experiment_id", "design", "guard", "status"),
    "prediction_intervention": ("intervention_id", "action", "arm", "experiment_id"),
    "prediction_effect_estimate": ("estimate_id", "claim_kind", "effect", "details"),
    "prediction_change_event": ("event_id", "scope", "effect", "started_at", "ended_at", "retracted_at"),
    "prediction_shadow_forecast": ("shadow_id", "model", "origin_ts", "horizon_min", "point", "abs_error"),
    "prediction_weather_hourly": ("hour_ts", "temp_f", "is_forecast", "source", "fetched_at"),
    "prediction_exceedance": ("exceedance_id", "probability", "window_start", "window_end", "hit_raw", "hit_mean"),
    "prediction_action_bet": ("bet_id", "skill", "context", "place", "p", "p_baseline", "counts", "result", "shadow"),
    "prediction_turn_self_bet": ("bet_id", "correlation_id", "faculty", "status", "stated_p", "stated_lo", "observed",
                                 "reference"),
    "prediction_reachable_forecast": ("forecast_id", "origin", "p", "p_state", "p_baseline", "served", "features",
                                      "happened", "p_no_hub", "p_no_outreach", "fit"),
    "prediction_act_chain_forecast": ("forecast_id", "origin", "probs", "served", "observed", "surprise", "excess"),
    "prediction_bill_forecast": ("bet_id", "origin", "period_start", "projected_kwh", "kwh_lo80", "usd_hi80",
                                 "settled_at", "kwh_in_80", "usd_in_80", "regrades"),
}
# Checked at boot only when family A runs (PREDICTION_FAMILY_A_ENABLED): the kill switch removes the
# dependency on the table (app/main.py).
FAMILY_TABLES = {
    "prediction_joint_surprise": ("joint_id", "family", "run_id", "status", "refusal", "difficulty", "d2",
                                  "p_static", "p_adaptive", "excess", "top_shares"),
}
JOINT_ISSUE_COLS = ("family", "run_id", "horizon_min", "issued_at", "origin_ts", "target_ts", "status", "refusal",
                    "n_forecast", "difficulty")
JOINT_SCORE_COLS = ("scored_at", "status", "n_observed", "d2", "p_static", "p_adaptive", "p", "calibration",
                    "calm_point", "excess", "top_shares")
ACTION_BET_BASE_COLS = ("bet_id", "domain", "body", "skill", "context", "place", "action", "model", "p", "p_baseline",
                        "level", "counts", "chosen_rank", "session_id", "placed_at", "settled_at", "result", "outcome",
                        "detail", "shadow")
ACTION_BET_COLS = ("bet_id", "domain", "body", "skill", "context", "place", "action", "model", "p", "p_baseline",
                   "level", "counts", "chosen_rank", "session_id", "placed_at", "expires_at", "settled_at", "result",
                   "outcome", "detail", "shadow", "prior", "settled_by", "prompted")
_ACTION_BET_WAYS_EXTRA = frozenset({"expires_at", "prior", "settled_by", "prompted"})
_ACTION_BET_JSONB = {"context", "action", "counts", "detail", "shadow", "prior"}
_SETTLED = "result IN ('success', 'failure')"
TURN_SELF_BET_COLS = ("bet_id", "correlation_id", "faculty", "claim_kind", "caller", "placed_at", "settled_at",
                      "status", "void_reason", "stated_p", "stated_lo", "stated_hi", "coverage", "observed", "reference",
                      "hit")


# Juniper's own messages to Orion: user turns outside Orion's own sessions (orion_journal, ...).
# Checked 2026-11-10: chat_history_log's non-empty prompts agree with this to within 1 of 121 rows.
JUNIPER_MESSAGE_SQL = "role = 'user' AND coalesce(session_id, '') NOT LIKE 'orion\\_%%'"
# Orion's unsolicited messages to Juniper (endogenous outreach, curiosity, retro commentary): the hub stamps
# client_meta.unsolicited = true (jsonb boolean; orion-hub outreach_provenance._meta_unsolicited).
# No session filter: with no browser attached, outreach is stored under orion_outreach (orion_journal before
# November), and it still reaches her (issue #4582: the filter dropped 70 of 417 rows in 30 days).
ORION_OUTREACH_SQL = "role = 'assistant' AND (metadata->'client_meta'->>'unsolicited') = 'true'"
REACHABLE_COLS = ("forecast_id", "origin", "window_end", "issued_at", "model", "p", "p_state", "p_baseline", "served",
                  "hours_since", "state_bucket", "local_hour", "n_messages", "features", "settled_at", "happened",
                  "n_in_window", "p_no_hub", "p_no_outreach", "fit")

REACHABLE_JSONB = ("features", "fit")

ACT_CHAIN_COLS = ("forecast_id", "origin", "window_end", "issued_at", "model", "served", "prev_state", "block",
                  "n_train", "k", "probs", "settled_at", "observed", "n_acts", "surprise", "excess")
_ACT_CHAIN_ISSUE = ACT_CHAIN_COLS[:11]
_ACT_CHAIN_JSONB = {"k", "probs"}

BILL_BET_COLS = ("bet_id", "usage_point_id", "bet_date", "origin", "as_of", "model", "period_start", "period_end",
                 "covered_through", "days_into_cycle", "remaining_days", "observed_kwh", "projected_kwh",
                 "projected_usd", "coverage", "kwh_lo80", "kwh_hi80", "usd_lo80", "usd_hi80", "range_reason",
                 "range_inputs", "tariff_version")
BILL_SETTLE_COLS = ("settled_at", "bill_period_start", "bill_period_end", "billed_kwh", "billed_usd", "billed_basis",
                    "kwh_in_80", "usd_in_80")
# orion-energy's tables (written by orion-sql-writer), read-only here.
ENERGY_INTERVAL_COLS = ("source", "usage_point_id", "interval_start", "interval_end", "energy_kwh", "quality",
                        "retrieved_at", "source_file")
ENERGY_BILL_COLS = ("source", "usage_point_id", "billing_period_start", "billing_period_end", "kwh_billed",
                    "energy_charge", "customer_charge", "adjustments", "fees", "taxes", "credits", "current_charges",
                    "amount_due", "due_date", "statement_artifact_id", "retrieved_at", "source_file")
ENERGY_READ_TIMEOUT_MS = 10_000
STREET_BANDS_READ_TIMEOUT_MS = 60_000    # app/street_bands.py, 28 days of vision_scene_inventory
STREET_RHYTHM_READ_TIMEOUT_MS = 10_000   # app/street_rhythm.py, vision_percept_expectation


def _since(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# Prefix match on series_id. ``starts_with`` is collation-independent; a ``>= lo AND < hi`` range is not:
# under the live en_US.utf8 collation punctuation is ignored at the first sort level, so the range
# ['family_a:', 'family_a;') matched 0 of 1,326 live rows (2026-11-13) and nothing was ever scored or pruned.


def _j(value: Any) -> str:
    return json.dumps(value, default=str, allow_nan=False)


# Read only after SET LOCAL ROLE orion_readonly (config/integration/postgres_table_writers.yaml).
WANT_REFUSAL_SQL = ("SELECT reason FROM public.want_ledger WHERE want_id = %s AND outcome <> 'funded' "
                    "AND reason <> ALL(%s) ORDER BY decided_at LIMIT 1")


class PostgresStore:
    def __init__(self, conninfo: str):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._conninfo = conninfo   # finding bets open their own short-lived connection (read_observable)
        self.pool = ConnectionPool(conninfo=conninfo, min_size=1, max_size=3, open=True,
                                   kwargs={"row_factory": dict_row, "autocommit": True,
                                           "application_name": "orion-prediction"})

    def close(self) -> None:
        self.pool.close()

    def require_login_role(self, role: str) -> None:
        from orion.postgres.dsn import require_role

        with self.pool.connection() as conn:
            row = conn.execute("SELECT current_user").fetchone()
            require_role(row["current_user"], role)

    def _all(self, sql: str, args: Sequence = ()) -> list[dict]:
        with self.pool.connection() as conn:
            cur = conn.execute(sql, args)
            return list(cur.fetchall()) if cur.description else []

    def check_schema(self, tables: dict | None = None) -> None:
        """Operator-applied migration (services/orion-sql-db/manual_migration_prediction_v1.sql)."""
        for table, cols in (TABLES if tables is None else tables).items():
            self._all(f"SELECT {', '.join(cols)} FROM {table} LIMIT 0")

    # --- telemetry ------------------------------------------------------------------------
    def points(self, spec: SeriesSpec, since: datetime, until: datetime | None = None) -> list[tuple[datetime, float | None]]:
        src = spec.source
        if src.kind == "biometrics":
            if not _KEY.match(src.key or ""):
                raise ValueError(f"bad measurement key {src.key!r}")
            sql = ("SELECT timestamp::timestamptz AS ts, (measurements->>%s)::float AS v FROM orion_biometrics_summary "
                   "WHERE node = %s AND timestamp >= %s AND measurements ? %s")
            args: list = [src.key, src.node, _since(since), src.key]
            if until is not None:
                sql += " AND timestamp < %s"
                args.append(_since(until))
        elif src.kind == "cooling":
            sql = "SELECT ts, cooling_watts AS v FROM home_cooling_sample WHERE role = %s AND ts >= %s"
            args = [src.role, since]
            if until is not None:
                sql += " AND ts < %s"
                args.append(until)
        elif src.kind == "cluster":
            sql = ("SELECT observed_at AS ts, (measurements_by_node->%s->>%s)::float AS v FROM orion_biometrics_cluster "
                   "WHERE observed_at >= %s AND (measurements_by_node->%s->>%s) IS NOT NULL")
            args = [src.node, src.key, since, src.node, src.key]
            if until is not None:
                sql += " AND observed_at < %s"
                args.append(until)
        elif src.kind == "weather":
            # Observed hours only: a stored forecast must never be read as if it had happened (an outage
            # would otherwise feed 48 h of forecasts in as history, invisibly).
            sql = "SELECT hour_ts AS ts, temp_f AS v FROM prediction_weather_hourly WHERE NOT is_forecast AND hour_ts >= %s"
            args = [since]
            if until is not None:
                sql += " AND hour_ts < %s"
                args.append(until)
        elif src.kind == "office_env":
            # The column name comes from an allowlist (app/series.py), never from the YAML as typed.
            if src.key not in OFFICE_ENV_KEYS:
                raise ValueError(f"bad office_env key {src.key!r}")
            # A stale or offline sample is not a reading (the producer already NULLs its values;
            # the flags are checked too so a future producer change cannot leak one in).
            sql = (f"SELECT ts, {src.key} AS v FROM office_env_sample WHERE node = %s AND ts >= %s "
                   f"AND sensor_online AND NOT stale AND {src.key} IS NOT NULL")
            args = [src.node, since]
            if until is not None:
                sql += " AND ts < %s"
                args.append(until)
            return [(r["ts"], r["v"]) for r in self._read_only(sql + " ORDER BY 1", args, OFFICE_ENV_READ_TIMEOUT_MS)]
        elif src.kind == "closet_env":
            # Same producer and table shape as office_env (orion-office-env with ENV_ROOM=closet ->
            # sql-writer). Column from the allowlist; stale/offline samples never read.
            if src.key not in CLOSET_ENV_KEYS:
                raise ValueError(f"bad closet_env key {src.key!r}")
            sql = (f"SELECT ts, {src.key} AS v FROM closet_env_sample WHERE node = %s AND ts >= %s "
                   f"AND sensor_online AND NOT stale AND {src.key} IS NOT NULL")
            args = [src.node, since]
            if until is not None:
                sql += " AND ts < %s"
                args.append(until)
            return [(r["ts"], r["v"]) for r in self._read_only(sql + " ORDER BY 1", args, OFFICE_ENV_READ_TIMEOUT_MS)]
        else:
            raise ValueError(f"unknown source kind {src.kind}")
        return [(r["ts"], r["v"]) for r in self._all(sql + " ORDER BY 1", args)]

    def _read_only(self, sql: str, args: Sequence, timeout_ms: int) -> list[dict]:
        """One read-only transaction with a statement timeout, for a table another service writes."""
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            return list(conn.execute(sql, args).fetchall())

    def first_reading(self, spec: SeriesSpec) -> datetime | None:
        """Earliest non-null reading of a cluster covariate (zero_before_first). Cached once found -- it
        never changes, and the scan costs ~0.7 s on the live fleet table; a None is re-checked hourly."""
        cache = self.__dict__.setdefault("_first_cache", {})
        hit = cache.get(spec.series_id)
        now = datetime.now(timezone.utc)
        if hit is not None and (hit[0] is not None or now - hit[1] < timedelta(hours=1)):
            return hit[0]
        src = spec.source
        if src.kind != "cluster":
            raise ValueError("zero_before_first is supported for cluster sources only")
        rows = self._all("SELECT min(observed_at) AS t FROM orion_biometrics_cluster "
                         "WHERE (measurements_by_node->%s->>%s) IS NOT NULL", (src.node, src.key))
        first = rows[0]["t"] if rows else None
        cache[spec.series_id] = (first, now)
        return first

    # --- weather ----------------------------------------------------------------------------
    def upsert_weather(self, rows: list[tuple[datetime, float | None, bool, str]], fetched_at: datetime) -> int:
        """(hour, temp_f, is_forecast, source). An observed value replaces a forecast; a forecast never
        replaces an observed value."""
        sql = ("INSERT INTO prediction_weather_hourly (hour_ts, temp_f, is_forecast, source, fetched_at) "
               "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (hour_ts) DO UPDATE SET temp_f = EXCLUDED.temp_f, "
               "is_forecast = EXCLUDED.is_forecast, source = EXCLUDED.source, fetched_at = EXCLUDED.fetched_at "
               "WHERE prediction_weather_hourly.is_forecast OR NOT EXCLUDED.is_forecast")
        with self.pool.connection() as conn, conn.transaction():
            for t, v, fc, src in rows:
                conn.execute(sql, (t, v, fc, src, fetched_at))
        return len(rows)

    def weather_span(self) -> tuple[datetime | None, datetime | None]:
        rows = self._all("SELECT min(hour_ts) AS lo, max(hour_ts) FILTER (WHERE NOT is_forecast) AS hi "
                         "FROM prediction_weather_hourly")
        return (rows[0]["lo"], rows[0]["hi"]) if rows else (None, None)

    def missing_weather_hours(self, start: datetime, end: datetime) -> list[datetime]:
        """Hours in [start, end) with no observed row (head of history and interior holes)."""
        rows = self._all("SELECT h AS t FROM generate_series(date_trunc('hour', %s::timestamptz), %s::timestamptz "
                         "- interval '1 hour', interval '1 hour') h WHERE NOT EXISTS (SELECT 1 FROM "
                         "prediction_weather_hourly w WHERE w.hour_ts = h AND NOT w.is_forecast) ORDER BY 1",
                         (start, end))
        return [r["t"] for r in rows]

    def event_times(self, source: str, event_type: str, stream_id: str | None, since: datetime, until: datetime,
                    limit: int) -> list[datetime]:
        """Timestamps of one event selector in [since, until), oldest first. Read-only transaction with a
        statement timeout: this reads a table other services write. Returns up to ``limit + 1`` rows so the
        caller can tell when it hit the cap."""
        if source not in EVENT_SOURCES:
            raise ValueError(f"unknown event source {source!r}")
        table, ts, kind, stream = EVENT_SOURCES[source]
        sql = f"SELECT {ts} AS ts FROM {table} WHERE {kind} = %s AND {ts} >= %s AND {ts} < %s"
        args: list = [event_type, since, until]
        if stream_id is not None:
            sql += f" AND {stream} = %s"
            args.append(stream_id)
        sql += f" ORDER BY {ts} LIMIT %s"
        args.append(limit + 1)
        return [r["ts"] for r in self._read_only(sql, args, EVENT_READ_TIMEOUT_MS)]

    # --- Family C Experiment 1: the fast lane, Kev and the town (read-only; other services write these) ------
    # Lane: role 'fast', or a QUEUED lease not yet placed whose work class is served first by fast
    # (config/gpu_pool.yaml classes: fast, metacog, commission). Test: tests/test_town_hold.py pins the class list.
    FAST_LANE_SQL = "(role = 'fast' OR (role IS NULL AND work_class IN ('fast', 'metacog', 'commission')))"

    def queued_fast_leases(self, older_than_sec: float, priorities: Sequence[str]) -> int:
        """Leases on the fast lane still queued for more than ``older_than_sec`` at one of ``priorities``."""
        rows = self._read_only(
            f"SELECT count(*) AS n FROM gpu_pool_leases WHERE status = 'queued' AND {self.FAST_LANE_SQL} "
            "AND priority = ANY(%s) AND queued_since < now() - make_interval(secs => %s)",
            [list(priorities), float(older_than_sec)], EVENT_READ_TIMEOUT_MS)
        return int(rows[0]["n"]) if rows else 0

    def lane_leases(self, since: datetime, until: datetime) -> list[dict]:
        """Fast-lane leases queued or granted in [since, until): holder, class, priority, status and times."""
        return self._read_only(
            "SELECT holder, work_class, priority, status, queued_since, granted_at, updated_at FROM gpu_pool_leases "
            f"WHERE {self.FAST_LANE_SQL} AND coalesce(queued_since, granted_at, created_at) >= %s "
            "AND coalesce(queued_since, granted_at, created_at) < %s", [since, until], EVENT_READ_TIMEOUT_MS)

    def kev_latencies(self, since: datetime, until: datetime) -> list[tuple[datetime, float]]:
        """Kev's (System One appraisal) per-appraisal latency, ms, generated in [since, until)."""
        rows = self._read_only(
            "SELECT generated_at AS ts, (frame_json->>'latency_ms')::float AS v FROM substrate_system_one_appraisal "
            "WHERE generated_at >= %s AND generated_at < %s AND frame_json ? 'latency_ms' ORDER BY 1",
            [since, until], EVENT_READ_TIMEOUT_MS)
        return [(r["ts"], r["v"]) for r in rows if r["v"] is not None]

    def town_acts(self, since: datetime, until: datetime) -> list[dict]:
        """``aitown.session`` play acts that overlap [since, until) (Orion's own town sessions)."""
        return self._read_only(
            "SELECT act_id, opened_at, closed_at FROM grammar_acts WHERE actor = 'aitown.session' "
            "AND opened_at < %s AND (closed_at IS NULL OR closed_at > %s) ORDER BY opened_at",
            [until, since], EVENT_READ_TIMEOUT_MS)

    def act_starts(self, actor: str, verb: str, since: datetime, until: datetime) -> list[datetime]:
        """When each act of one actor started, in [since, until)."""
        rows = self._read_only(
            "SELECT opened_at FROM grammar_acts WHERE actor = %s AND verb = %s AND opened_at >= %s AND opened_at < %s "
            "ORDER BY opened_at", [actor, verb, since, until], EVENT_READ_TIMEOUT_MS)
        return [r["opened_at"] for r in rows]

    def want_refusal(self, want_id: str, no_answer: Sequence[str]) -> str | None:
        """Why the body economy said no to this want, or None if it never did. ``no_answer``: reasons that mean it
        could not decide. Read as orion_readonly, so this login needs no grant on another service's ledger."""
        import psycopg
        from psycopg.rows import dict_row

        # Its own application_name: SET LOCAL ROLE does not change usename, and the live drift check would take this
        # session's reads for the service's own.
        with psycopg.connect(self._conninfo, autocommit=True, row_factory=dict_row, connect_timeout=10,
                             application_name="orion-prediction-want-refusal") as conn, conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {int(EVENT_READ_TIMEOUT_MS)}")
            conn.execute("SET LOCAL ROLE orion_readonly")
            r = conn.execute(WANT_REFUSAL_SQL, (want_id, list(no_answer))).fetchone()
        return r["reason"] if r else None

    # --- model runs -----------------------------------------------------------------------
    def insert_runs(self, rows: list[dict]) -> None:
        cols = ("run_id", "selection_id", "series_id", "kind", "model", "fitted_at", "train_start", "train_end",
                "n_obs", "grain_min", "usable_seasonalities", "refused_seasonalities", "n_windows", "metrics",
                "assignment", "served_baseline", "backtest_seconds", "residual_paths", "errors")
        jsonb = {"usable_seasonalities", "refused_seasonalities", "metrics", "assignment", "residual_paths", "errors"}
        sql = (f"INSERT INTO prediction_model_run ({', '.join(cols)}) VALUES "
               f"({', '.join('%s::jsonb' if c in jsonb else '%s' for c in cols)})")
        with self.pool.connection() as conn, conn.transaction():
            for r in rows:
                conn.execute(sql, [(_j(r[c]) if c in jsonb else r[c]) for c in cols])

    def latest_selection(self, series_id: str) -> list[dict]:
        return self._all(
            "SELECT * FROM prediction_model_run WHERE selection_id = ("
            " SELECT selection_id FROM prediction_model_run WHERE series_id = %s ORDER BY fitted_at DESC LIMIT 1)"
            " ORDER BY kind, model", (series_id,))

    # --- forecasts + scores ---------------------------------------------------------------
    def last_origin(self, series_id: str) -> datetime | None:
        rows = self._all("SELECT max(origin_ts) AS o FROM prediction_forecast "
                         "WHERE series_id = %s AND role = 'champion'", (series_id,))
        return rows[0]["o"] if rows else None

    def last_issued(self, series_id: str) -> datetime | None:
        rows = self._all("SELECT max(issued_at) AS i FROM prediction_forecast WHERE series_id = %s", (series_id,))
        return rows[0]["i"] if rows else None

    def latest_forecast(self, series_id: str) -> list[dict]:
        return self._all(
            "SELECT * FROM prediction_forecast WHERE series_id = %s AND role = 'champion' AND origin_ts = ("
            " SELECT max(origin_ts) FROM prediction_forecast WHERE series_id = %s AND role = 'champion')"
            " ORDER BY horizon_min", (series_id, series_id))

    def due_for_scoring(self, series_id: str, before: datetime, limit: int = 2000) -> list[dict]:
        # role / origin / interval_source / served_model feed the surprise event gate
        # (app/surprise.py event_gate). served_model is the model that served this horizon in the run
        # that ISSUED the forecast, not whichever serves at scoring time.
        return self._all(
            "SELECT f.forecast_id, f.role, f.horizon_min, f.origin_ts, f.issued_at, f.target_ts, "
            "f.quantiles, f.point, f.interval_source, r.assignment ->> f.horizon_min::text AS served_model "
            "FROM prediction_forecast f LEFT JOIN prediction_model_run r ON r.run_id = f.run_id "
            "WHERE f.series_id = %s AND f.scored_at IS NULL AND f.target_ts < %s ORDER BY f.target_ts LIMIT %s",
            (series_id, before, limit))

    def write_scores(self, scores: list[dict]) -> None:
        sql = ("UPDATE prediction_forecast SET scored_at = %s, score_status = %s, actual = %s, abs_error = %s, "
               "in_80 = %s, in_95 = %s WHERE forecast_id = %s AND scored_at IS NULL")
        with self.pool.connection() as conn, conn.transaction():
            for s in scores:
                conn.execute(sql, (s["scored_at"], s["score_status"], s["actual"], s["abs_error"], s["in_80"],
                                   s["in_95"], s["forecast_id"]))

    def live_scores(self, series_id: str, since: datetime) -> list[dict]:
        return self._all(
            "SELECT role, origin_ts, horizon_min, point, abs_error, in_80, in_95 FROM prediction_forecast "
            "WHERE series_id = %s AND score_status = 'scored' AND target_ts >= %s ORDER BY horizon_min, origin_ts",
            (series_id, since))

    def daily_skill_pairs(self, series_ids: Sequence[str], horizon_min: int, since: datetime) -> list[dict]:
        """Per series and UTC day of origin: paired scored champion/baseline rows at one horizon, and each role's
        MAE (app/learning_progress.py). Pairs share ``origin_ts`` and ``horizon_min``."""
        return self._all(
            "SELECT c.series_id, (c.origin_ts AT TIME ZONE 'UTC')::date AS day, count(*) AS pairs, "
            "avg(c.abs_error) AS mae_champion, avg(b.abs_error) AS mae_baseline "
            "FROM prediction_forecast c JOIN prediction_forecast b ON b.series_id = c.series_id "
            "AND b.origin_ts = c.origin_ts AND b.horizon_min = c.horizon_min AND b.role = 'baseline' "
            "AND b.series_id = ANY(%s) AND b.horizon_min = %s AND b.origin_ts >= %s "
            "WHERE c.series_id = ANY(%s) AND c.role = 'champion' AND c.horizon_min = %s AND c.origin_ts >= %s "
            "AND c.abs_error IS NOT NULL AND b.abs_error IS NOT NULL GROUP BY 1, 2",
            (list(series_ids), horizon_min, since, list(series_ids), horizon_min, since))

    def daily_rosters(self, series_ids: Sequence[str], since: datetime) -> list[dict]:
        """Per series and UTC day: the model names fitted (kind 'model') plus the selection config of the day's
        last champion_blend run (gate rule version, covariates; a missing list reads as [], as the engine's restore
        does), sorted (``learning_progress.roster_keys``). The
        config is read from a week before ``since`` so the first day has one."""
        from app.learning_progress import roster_keys

        models = self._all(
            "SELECT series_id, (fitted_at AT TIME ZONE 'UTC')::date AS day, "
            "array_agg(DISTINCT model ORDER BY model) AS models FROM prediction_model_run "
            "WHERE series_id = ANY(%s) AND kind = 'model' AND fitted_at >= %s GROUP BY 1, 2",
            (list(series_ids), since))
        config = self._all(
            "SELECT DISTINCT ON (series_id, (fitted_at AT TIME ZONE 'UTC')::date) series_id, "
            "(fitted_at AT TIME ZONE 'UTC')::date AS day, metrics ->> 'gate_version' AS gate_version, "
            "COALESCE(metrics -> 'covariates', '[]'::jsonb)::text AS covariates, "
            "COALESCE(metrics -> 'overlap_covariates', '[]'::jsonb)::text AS overlap_covariates "
            "FROM prediction_model_run WHERE series_id = ANY(%s) AND kind = 'champion_blend' "
            "AND fitted_at >= %s - interval '7 days' ORDER BY series_id, (fitted_at AT TIME ZONE 'UTC')::date, fitted_at DESC",
            (list(series_ids), since))
        return roster_keys(models, config)

    def champion_pool(self, series_id: str, since: datetime, max_horizon_min: int) -> list[dict]:
        """Scored champion rows for the adaptive range (app/adaptive.py), each with ``owner``: the model
        its run served at that horizon (prediction_model_run.assignment)."""
        return self._all(
            "SELECT f.origin_ts, f.horizon_min, f.point, f.actual, f.interval_source, "
            "r.assignment ->> f.horizon_min::text AS owner "
            "FROM prediction_forecast f JOIN prediction_model_run r ON r.run_id = f.run_id "
            "WHERE f.series_id = %s AND f.role = 'champion' AND f.scored_at IS NOT NULL "
            "AND f.score_status = 'scored' AND f.target_ts >= %s AND f.horizon_min <= %s",
            (series_id, since, max_horizon_min))

    def scored_with_quantiles(self, series_id: str, since: datetime) -> list[dict]:
        """Scored rows with what surprise needs (the surprise calm check)."""
        return self._all(
            "SELECT role, origin_ts, horizon_min, actual, quantiles, interval_source FROM prediction_forecast "
            "WHERE series_id = %s AND score_status = 'scored' AND target_ts >= %s ORDER BY horizon_min, origin_ts",
            (series_id, since))

    # --- shadow forecasts ---------------------------------------------------------------------
    def insert_shadow(self, rows: list[dict]) -> None:
        """Shadow rows in their OWN transaction, after the served issue committed: a shadow failure
        (or a missing table) never costs the served forecast."""
        with self.pool.connection() as conn, conn.transaction():
            for r in rows:
                conn.execute("INSERT INTO prediction_shadow_forecast (series_id, model, issued_at, origin_ts, target_ts, "
                             "horizon_min, point) VALUES (%s,%s,%s,%s,%s,%s,%s) "
                             "ON CONFLICT (series_id, model, origin_ts, horizon_min) DO NOTHING",
                             (r["series_id"], r["model"], r["issued_at"], r["origin_ts"], r["target_ts"],
                              r["horizon_min"], r["point"]))

    def prune_shadow(self, series_id: str, before: datetime) -> int:
        """Retention for this service's own shadow table (verdicts look back at most ~25 days)."""
        rows = self._all("DELETE FROM prediction_shadow_forecast WHERE series_id = %s AND target_ts < %s "
                         "RETURNING 1", (series_id, before))
        return len(rows)

    def due_shadow(self, series_id: str, before: datetime, limit: int = 5000) -> list[dict]:
        return self._all("SELECT shadow_id, target_ts, point FROM prediction_shadow_forecast "
                         "WHERE series_id = %s AND scored_at IS NULL AND target_ts < %s ORDER BY target_ts LIMIT %s",
                         (series_id, before, limit))

    def write_shadow_scores(self, rows: list[dict]) -> None:
        with self.pool.connection() as conn, conn.transaction():
            for r in rows:
                conn.execute("UPDATE prediction_shadow_forecast SET scored_at = %s, actual = %s, abs_error = %s "
                             "WHERE shadow_id = %s AND scored_at IS NULL",
                             (r["scored_at"], r["actual"], r["abs_error"], r["shadow_id"]))

    def shadow_pairs(self, series_id: str, since: datetime) -> list[dict]:
        """Scored shadow forecasts with the baseline forecast for the same origin + horizon."""
        return self._all(
            "SELECT s.model, s.horizon_min, s.origin_ts, s.abs_error AS shadow_err, b.abs_error AS base_err "
            "FROM prediction_shadow_forecast s JOIN prediction_forecast b ON b.series_id = s.series_id "
            "AND b.role = 'baseline' AND b.origin_ts = s.origin_ts AND b.horizon_min = s.horizon_min "
            "WHERE s.series_id = %s AND s.scored_at IS NOT NULL AND s.abs_error IS NOT NULL "
            "AND b.score_status = 'scored' AND s.target_ts >= %s "
            "ORDER BY s.model, s.horizon_min, s.origin_ts", (series_id, since))

    # --- multivariate families (app/family_a_live.py) -------------------------------------------
    # Reading rows live in prediction_forecast / prediction_shadow_forecast under series_id
    # '<family>:<reading id>'; ``prefix`` is that '<family>:', matched with starts_with() (never LIKE: '_'
    # is a LIKE wildcard; never a >=/< range: collation-dependent, see the note at the top). Due/prune
    # queries use the partial unscored index via target_ts. The joint row per bucket and horizon lives
    # in prediction_joint_surprise.
    def run_metrics(self, run_id: Any) -> dict | None:
        rows = self._all("SELECT run_id, metrics, assignment FROM prediction_model_run WHERE run_id = %s", (run_id,))
        return rows[0] if rows else None

    def family_last_origin(self, family: str) -> datetime | None:
        rows = self._all("SELECT max(origin_ts) AS o FROM prediction_joint_surprise WHERE family = %s", (family,))
        return rows[0]["o"] if rows else None

    def insert_family_issue(self, forecast_rows: list[dict], joint_rows: list[dict]) -> None:
        """One issue's reading rows and joint rows in ONE transaction (a failure leaves neither)."""
        f_sql = ("INSERT INTO prediction_forecast (run_id, series_id, model, role, issued_at, origin_ts, target_ts, "
                 "horizon_min, point, quantiles, interval_source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) "
                 "ON CONFLICT (series_id, role, origin_ts, horizon_min) DO NOTHING")
        j_sql = (f"INSERT INTO prediction_joint_surprise ({', '.join(JOINT_ISSUE_COLS)}) VALUES "
                 f"({', '.join('%s::jsonb' if c == 'refusal' else '%s' for c in JOINT_ISSUE_COLS)}) "
                 "ON CONFLICT (family, origin_ts, horizon_min) DO NOTHING")
        with self.pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                if forecast_rows:
                    cur.executemany(f_sql, [(r["run_id"], r["series_id"], r["model"], r["role"], r["issued_at"],
                                             r["origin_ts"], r["target_ts"], r["horizon_min"], r["point"],
                                             _j(r["quantiles"]), r.get("interval_source")) for r in forecast_rows])
                if joint_rows:
                    cur.executemany(j_sql, [tuple(_j(r.get(c)) if c == "refusal" and r.get(c) is not None
                                                  else r.get(c) for c in JOINT_ISSUE_COLS) for r in joint_rows])

    def family_due(self, family: str, prefix: str, before: datetime, limit: int = 2000) -> tuple[list[dict], list[dict]]:
        """(joint rows still 'issued', reading rows unscored) whose target bucket started before ``before``."""
        joints = self._all(
            "SELECT joint_id, run_id, horizon_min, origin_ts, target_ts, difficulty FROM prediction_joint_surprise "
            "WHERE family = %s AND status = 'issued' AND target_ts < %s ORDER BY target_ts LIMIT %s",
            (family, before, limit))
        readings = self._all(
            "SELECT forecast_id, run_id, series_id, horizon_min, origin_ts, target_ts, point, quantiles "
            "FROM prediction_forecast WHERE starts_with(series_id, %s) AND scored_at IS NULL "
            "AND target_ts < %s ORDER BY target_ts LIMIT %s", (prefix, before, limit * 100))
        return joints, readings

    def family_due_joints(self, families: list[str], origins: list[datetime]) -> list[dict]:
        """Joint-group rows (family_a_body / family_a_room) still 'issued' at these origins: the origins of the
        blended rows taken this scoring pass. They score from the same reading rows as their blended row.
        Served by the (family, origin_ts, horizon_min) unique index; bounded by the blended pass limit."""
        if not origins:
            return []
        return self._all(
            "SELECT joint_id, family, run_id, horizon_min, origin_ts, target_ts, difficulty FROM prediction_joint_surprise "
            "WHERE family = ANY(%s) AND origin_ts = ANY(%s) AND status = 'issued'",
            (list(families), list(origins)))

    def write_family_scores(self, reading_scores: list[dict], joint_scores: list[dict]) -> None:
        r_sql = ("UPDATE prediction_forecast SET scored_at = %s, score_status = %s, actual = %s, abs_error = %s, "
                 "in_80 = %s, in_95 = %s WHERE forecast_id = %s AND scored_at IS NULL")
        j_sql = (f"UPDATE prediction_joint_surprise SET "
                 f"{', '.join(c + (' = %s::jsonb' if c == 'top_shares' else ' = %s') for c in JOINT_SCORE_COLS)} "
                 "WHERE joint_id = %s AND status = 'issued'")
        with self.pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                if reading_scores:
                    cur.executemany(r_sql, [(s["scored_at"], s["score_status"], s["actual"], s["abs_error"],
                                             s["in_80"], s["in_95"], s["forecast_id"]) for s in reading_scores])
                if joint_scores:
                    cur.executemany(j_sql, [tuple(_j(s.get(c)) if c == "top_shares" and s.get(c) is not None
                                                  else s.get(c) for c in JOINT_SCORE_COLS) + (s["joint_id"],)
                                            for s in joint_scores])

    def family_champion_pool(self, series_ids: list[str], since: datetime, max_horizon_min: int) -> list[dict]:
        """Scored champion rows of the named family readings with targets at or after ``since``, for the
        per-reading adaptive range (app/adaptive.py). ``owner`` = the rung that served the row (family rows
        store it as ``model``). Equality on series_id (never a string range: en_US collation, #3334) and
        ``scored_at IS NOT NULL`` so prediction_forecast_scored_idx serves it."""
        return self._all(
            "SELECT series_id, origin_ts, target_ts, horizon_min, point, actual, interval_source, in_80, "
            "model AS owner FROM prediction_forecast WHERE series_id = ANY(%s) AND role = 'champion' "
            "AND scored_at IS NOT NULL AND score_status = 'scored' AND target_ts >= %s AND horizon_min <= %s",
            (list(series_ids), since, max_horizon_min))

    def family_recent_scored(self, family: str, since: datetime) -> list[dict]:
        """Scored joint rows with targets after ``since`` (the adaptive difficulty)."""
        return self._all("SELECT horizon_min, target_ts, d2, n_observed FROM prediction_joint_surprise "
                         "WHERE family = %s AND status = 'scored' AND target_ts > %s", (family, since))

    def family_joint_rows(self, family: str, since: datetime) -> list[dict]:
        """Every joint row with a target after ``since`` (the calm check and /health)."""
        return self._all("SELECT * FROM prediction_joint_surprise WHERE family = %s AND target_ts >= %s "
                         "ORDER BY horizon_min, target_ts", (family, since))

    def family_due_shadow(self, prefix: str, before: datetime, limit: int = 200000) -> list[dict]:
        return self._all("SELECT shadow_id, series_id, target_ts, point FROM prediction_shadow_forecast "
                         "WHERE starts_with(series_id, %s) AND scored_at IS NULL AND target_ts < %s "
                         "ORDER BY target_ts LIMIT %s", (prefix, before, limit))

    def write_family_shadow_scores(self, rows: list[dict]) -> None:
        with self.pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                cur.executemany("UPDATE prediction_shadow_forecast SET scored_at = %s, actual = %s, abs_error = %s "
                                "WHERE shadow_id = %s AND scored_at IS NULL",
                                [(r["scored_at"], r["actual"], r["abs_error"], r["shadow_id"]) for r in rows])

    def insert_family_shadow(self, rows: list[dict]) -> None:
        """Own transaction, after the served issue committed (a shadow failure never costs it)."""
        with self.pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO prediction_shadow_forecast (series_id, model, issued_at, origin_ts, "
                                "target_ts, horizon_min, point) VALUES (%s,%s,%s,%s,%s,%s,%s) "
                                "ON CONFLICT (series_id, model, origin_ts, horizon_min) DO NOTHING",
                                [(r["series_id"], r["model"], r["issued_at"], r["origin_ts"], r["target_ts"],
                                  r["horizon_min"], r["point"]) for r in rows])

    def prune_family(self, prefix: str, before: datetime) -> int:
        """Retention for one family's reading rows (forecast + shadow). Joint rows are kept."""
        n = 0
        with self.pool.connection() as conn:
            for table in ("prediction_forecast", "prediction_shadow_forecast"):
                cur = conn.execute(f"DELETE FROM {table} WHERE starts_with(series_id, %s) "
                                   "AND target_ts < %s", (prefix, before))
                n += max(int(cur.rowcount or 0), 0)
        return n

    # --- exceedance probabilities + outcomes ----------------------------------------------
    def insert_issue(self, forecast_rows: list[dict], exceedance_rows: list[dict]) -> None:
        """One issue's forecast rows and threshold probabilities in ONE transaction: a failure leaves
        neither, so the next tick re-issues the bucket instead of skipping it half-written."""
        f_sql = ("INSERT INTO prediction_forecast (run_id, series_id, model, role, issued_at, origin_ts, target_ts, "
                 "horizon_min, point, quantiles, interval_source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) "
                 "ON CONFLICT (series_id, role, origin_ts, horizon_min) DO NOTHING")
        e_sql = ("INSERT INTO prediction_exceedance (series_id, origin_ts, issued_at, name, threshold, window_start, "
                 "window_end, probability, n_paths, served_baseline) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                 "ON CONFLICT (series_id, origin_ts, name) DO NOTHING")
        with self.pool.connection() as conn, conn.transaction():
            for r in forecast_rows:
                conn.execute(f_sql, (r["run_id"], r["series_id"], r["model"], r["role"], r["issued_at"],
                                     r["origin_ts"], r["target_ts"], r["horizon_min"], r["point"], _j(r["quantiles"]),
                                     r.get("interval_source")))
            for r in exceedance_rows:
                conn.execute(e_sql, (r["series_id"], r["origin_ts"], r["issued_at"], r["name"], r["threshold"],
                                     r["window_start"], r["window_end"], r["probability"], r["n_paths"],
                                     r["served_baseline"]))

    def due_exceedances(self, series_id: str, before: datetime, limit: int = 2000) -> list[dict]:
        return self._all("SELECT exceedance_id, threshold, window_start, window_end FROM prediction_exceedance "
                         "WHERE series_id = %s AND scored_at IS NULL AND window_end <= %s ORDER BY window_start LIMIT %s",
                         (series_id, before, limit))

    def write_exceedance_outcomes(self, rows: list[dict]) -> None:
        sql = ("UPDATE prediction_exceedance SET scored_at = %s, hit_raw = %s, hit_mean = %s, max_raw = %s, "
               "n_readings = %s, n_buckets_observed = %s WHERE exceedance_id = %s AND scored_at IS NULL")
        with self.pool.connection() as conn, conn.transaction():
            for r in rows:
                conn.execute(sql, (r["scored_at"], r["hit_raw"], r["hit_mean"], r["max_raw"], r["n_readings"],
                                   r["n_buckets_observed"], r["exceedance_id"]))

    def graded_exceedances(self, series_id: str, since: datetime) -> list[dict]:
        return self._all("SELECT name, threshold, window_start, window_end, probability, hit_raw, hit_mean, "
                         "served_baseline FROM prediction_exceedance "
                         "WHERE series_id = %s AND scored_at IS NOT NULL AND n_readings > 0 "
                         "AND probability IS NOT NULL AND window_start >= %s", (series_id, since))

    # --- interventions, experiments, effects ----------------------------------------------
    def insert_intervention(self, row: dict) -> dict:
        row = {"intervention_id": str(uuid.uuid4()), "arm": None, "experiment_id": None, "notes": "",
               "created_at": datetime.now(timezone.utc), **row}
        self._all(
            "INSERT INTO prediction_intervention (intervention_id, action, started_at, ended_at, arm, experiment_id, "
            "source, notes, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (row["intervention_id"], row["action"], row["started_at"], row["ended_at"], row["arm"],
             row["experiment_id"], row["source"], row["notes"], row["created_at"]))
        return row

    def interventions(self, action: str | None = None, experiment_id: str | None = None, limit: int = 500) -> list[dict]:
        where, args = [], []
        if action:
            where.append("action = %s")
            args.append(action)
        if experiment_id:
            where.append("experiment_id = %s")
            args.append(experiment_id)
        sql = "SELECT * FROM prediction_intervention"
        if where:
            sql += " WHERE " + " AND ".join(where)
        return self._all(sql + " ORDER BY started_at DESC LIMIT %s", (*args, limit))

    def intervention(self, intervention_id: str) -> dict | None:
        rows = self._all("SELECT * FROM prediction_intervention WHERE intervention_id = %s", (intervention_id,))
        return rows[0] if rows else None

    def insert_experiment(self, row: dict) -> None:
        self._all(
            "INSERT INTO prediction_experiment (experiment_id, action, series_id, created_at, burn_in_min, design, "
            "guard, status) VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,'designed')",
            (row["experiment_id"], row["action"], row["series_id"], row["created_at"], row["burn_in_min"],
             _j(row["design"]), _j(row["guard"])))

    def experiment(self, experiment_id: str) -> dict | None:
        rows = self._all("SELECT * FROM prediction_experiment WHERE experiment_id = %s", (experiment_id,))
        return rows[0] if rows else None

    def experiments(self, status: str | None = None, limit: int = 500, action: str | None = None,
                    series_id: str | None = None) -> list[dict]:
        asked = {k: v for k, v in (("status", status), ("action", action), ("series_id", series_id)) if v}
        where = " WHERE " + " AND ".join(f"{k} = %s" for k in asked) if asked else ""
        return self._all(f"SELECT * FROM prediction_experiment{where} ORDER BY created_at DESC LIMIT %s",
                         (*asked.values(), limit))

    def set_experiment_status(self, experiment_id: str, status: str) -> None:
        self._all("UPDATE prediction_experiment SET status = %s WHERE experiment_id = %s", (status, experiment_id))

    def insert_effect(self, row: dict) -> dict:
        """A row that brings its own ``estimate_id`` is stored once: a second insert of that id changes nothing."""
        row = {"estimate_id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc),
               "intervention_id": None, "experiment_id": None, **row}
        self._all(
            "INSERT INTO prediction_effect_estimate (estimate_id, action, series_id, claim_kind, intervention_id, "
            "experiment_id, effect, ci_lo, ci_hi, p_value, n, details, created_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (estimate_id) DO NOTHING",
            (row["estimate_id"], row["action"], row["series_id"], row["claim_kind"], row["intervention_id"],
             row["experiment_id"], row["effect"], row["ci_lo"], row["ci_hi"], row["p_value"], row["n"],
             _j(row["details"]), row["created_at"]))
        return row

    # --- change events ----------------------------------------------------------------------
    def change_events(self) -> list[dict]:
        return self._all("SELECT event_id, scope, effect, started_at, ended_at, title, notes, source, created_at "
                         "FROM prediction_change_event WHERE retracted_at IS NULL ORDER BY started_at")

    def retract_change_event(self, event_id: str) -> bool:
        rows = self._all("UPDATE prediction_change_event SET retracted_at = now() WHERE event_id = %s "
                         "AND retracted_at IS NULL RETURNING event_id", (event_id,))
        return bool(rows)

    def insert_change_event(self, row: dict) -> dict:
        row = {"event_id": str(uuid.uuid4()), "ended_at": None, "notes": "",
               "created_at": datetime.now(timezone.utc), **row}
        self._all("INSERT INTO prediction_change_event (event_id, scope, effect, started_at, ended_at, title, notes, "
                  "source, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                  (row["event_id"], row["scope"], row["effect"], row["started_at"], row["ended_at"], row["title"],
                   row["notes"], row["source"], row["created_at"]))
        return row

    def effects(self, action: str, series_id: str) -> list[dict]:
        return self._all("SELECT * FROM prediction_effect_estimate WHERE action = %s AND series_id = %s "
                         "ORDER BY created_at DESC LIMIT 200", (action, series_id))

    # --- action bets (manual_migration_prediction_action_bet_v1.sql) ----------------------------
    @staticmethod
    def _bet(row: dict | None) -> dict | None:
        if row is None:
            return None
        # Only the columns this code knows: a column added by a later migration (applied before this
        # service rebuilds) must not reach ActionBetV1 (extra=forbid) and turn every call into a 500.
        row = {k: v for k, v in dict(row).items() if k in ACTION_BET_COLS}
        row["detail"] = row.get("detail") or {}
        row["context"] = row.get("context") or {}
        row["action"] = row.get("action") or {}
        return row

    def action_bet_counts(self, domain: str | None, skills: Sequence[str] | None, places: Sequence[str] | None,
                          body: str | None = None, combos: bool = False) -> list[dict]:
        """Settled success/failure counts in ONE query: per skill over every domain, per
        (domain, skill, context), per (domain, place). ``None`` for skills/places/domain = all.
        ``body`` narrows every level: no body's bets move another's. None = every body.
        ``combos`` adds each distinct (domain, skill, context, place) that has a place (for /live)."""
        parts, args = [], []
        # Skill and situation levels weigh each place as one unit (1/n per bet), see action_bets.py.
        weighted = ("(SELECT *, CASE WHEN place IS NULL THEN 1.0 ELSE 1.0 / count(*) OVER (PARTITION BY body, domain, place) "
                    f"END AS w FROM prediction_action_bet WHERE {_SETTLED}) AS weighted")
        wsum = ("COALESCE(sum(w) FILTER (WHERE result = 'success'), 0) AS successes, "
                "COALESCE(sum(w) FILTER (WHERE result = 'failure'), 0) AS failures")
        where = ["TRUE"]
        if skills is not None:
            where.append("skill = ANY(%s)")
            args.append(list(skills))
        if body is not None:
            where.append("body = %s")
            args.append(body)
        parts.append("SELECT 'skill' AS level, skill, NULL::text AS domain, NULL::jsonb AS context, NULL::text AS place, "
                     f"{wsum} FROM {weighted} WHERE {' AND '.join(where)} GROUP BY skill")
        scope, scope_args = [_SETTLED], []
        if domain is not None:
            scope.append("domain = %s")
            scope_args.append(domain)
        if body is not None:
            scope.append("body = %s")
            scope_args.append(body)
        sit = list(scope)
        sit_args = list(scope_args)
        if skills is not None:
            sit.append("skill = ANY(%s)")
            sit_args.append(list(skills))
        parts.append("SELECT 'situation', skill, domain, context, NULL::text, "
                     f"{wsum} FROM {weighted} WHERE {' AND '.join(sit)} GROUP BY skill, domain, context")
        args += sit_args
        if places is None or places:
            pl = list(scope) + ["place IS NOT NULL"]
            pl_args = list(scope_args)
            if places is not None:
                pl.append("place = ANY(%s)")
                pl_args.append(list(places))
            parts.append("SELECT 'place', NULL::text, domain, NULL::jsonb, place, "
                         "(count(*) FILTER (WHERE result = 'success'))::numeric, "
                         "(count(*) FILTER (WHERE result = 'failure'))::numeric "
                         f"FROM prediction_action_bet WHERE {' AND '.join(pl)} GROUP BY domain, place")
            args += pl_args
            if combos:
                parts.append("SELECT 'combo', skill, domain, context, place, 0::numeric, 0::numeric "
                             f"FROM prediction_action_bet WHERE {' AND '.join(pl)} GROUP BY skill, domain, context, place")
                args += pl_args
        return self._all(" UNION ALL ".join(parts), args)

    # --- turn self-bets (manual_migration_prediction_turn_self_bet_v1.sql) -----------------------
    def pending_turn_self_bets(self, since: datetime, limit: int) -> list[dict]:
        """Stance bets (thought_decision.self_prediction, A1) with no settled rows yet, oldest first,
        each with its turn record's run_artifact (None until the turn has finished). The naive
        timestamps in both tables are UTC."""
        return self._all(
            # DISTINCT ON: correlation_id is not unique in thought_decision; keep its first stance row.
            "SELECT * FROM (SELECT DISTINCT ON (d.correlation_id) d.correlation_id, d.session_id, "
            "d.created_at AT TIME ZONE 'UTC' AS created_at, d.self_prediction, h.run_artifact "
            "FROM thought_decision d LEFT JOIN harness_turn_trace h ON h.correlation_id = d.correlation_id "
            "WHERE d.self_prediction IS NOT NULL AND d.created_at >= %s AND NOT EXISTS ("
            "SELECT 1 FROM prediction_turn_self_bet b WHERE b.correlation_id = d.correlation_id) "
            "ORDER BY d.correlation_id, d.created_at) first ORDER BY created_at LIMIT %s",
            (since.astimezone(timezone.utc).replace(tzinfo=None), limit))

    def insert_turn_self_bets(self, rows: Sequence[dict]) -> int:
        """All rows of a pass in one statement; a bet already settled is left as it was."""
        if not rows:
            return 0
        cols = TURN_SELF_BET_COLS
        written = 0
        for i in range(0, len(rows), 1000):  # 1000 x 16 params, well under Postgres's 65535 per statement
            chunk = rows[i:i + 1000]
            values = ", ".join(["(" + ", ".join(["%s"] * len(cols)) + ")"] * len(chunk))
            args = [r[c] for r in chunk for c in cols]
            written += len(self._all(f"INSERT INTO prediction_turn_self_bet ({', '.join(cols)}) VALUES {values} "
                                     "ON CONFLICT (bet_id) DO NOTHING RETURNING bet_id", args))
        return written

    def turn_size_history(self, since: datetime) -> list[dict]:
        """Executed turns' true sizes (the v1 range faculties' observed), for the relative bets'
        reference (manual_migration_prediction_turn_self_bet_reference_v1.sql)."""
        return self._all("SELECT caller, faculty, placed_at, observed FROM prediction_turn_self_bet "
                         "WHERE faculty IN ('turn.self.steps', 'turn.self.reply_length') AND observed IS NOT NULL "
                         "AND placed_at >= %s", (since,))

    def turn_surprise_calibration_rows(self, caller: str, faculties: Sequence[str], since: datetime) -> list[dict]:
        """Graded probability bets of one caller and the given faculties placed since ``since``: the
        held-out calibration history for chat-turn surprise (app/turn_surprise.py)."""
        return self._all("SELECT faculty, caller, placed_at, settled_at, status, stated_p, hit "
                         "FROM prediction_turn_self_bet WHERE caller = %s AND faculty = ANY(%s) "
                         "AND status IN ('happened', 'not_happened') AND stated_p IS NOT NULL AND placed_at >= %s "
                         "ORDER BY placed_at", (caller, list(faculties), since))

    # --- finding bets (app/finding_bets.py; manual_migration_curiosity_finding_bet_v1.sql, Hub's table) -------
    def pending_finding_bets(self, now: datetime, limit: int) -> list[dict]:
        """Placed curiosity finding bets whose deadline has passed and that have no graded row yet, oldest
        deadline first. [] while Hub's table is not migrated."""
        if not self._all("SELECT to_regclass('curiosity_finding_bet') IS NOT NULL AS present")[0]["present"]:
            return []
        return self._all(
            "SELECT b.run_id, b.placed_at, b.observable, b.expected_op, b.expected_a, b.expected_b, b.deadline, "
            "b.stated_p FROM curiosity_finding_bet b WHERE b.status = 'placed' AND b.deadline <= %s "
            "AND NOT EXISTS (SELECT 1 FROM prediction_turn_self_bet s WHERE s.bet_id = 'curiosity.finding:' || b.run_id) "
            "ORDER BY b.deadline LIMIT %s", (now, limit))

    # --- answer checks (app/answer_checks.py; manual_migration_self_answer_check_v1.sql, Hub writes the checks) ----
    def due_answer_checks(self, read_before: datetime, limit: int) -> list[dict]:
        """Live checks never read, or last read at or before ``read_before``: never read first, then the longest ago.
        [] while the tables are not migrated."""
        if not self._all("SELECT to_regclass('self_answer_check') IS NOT NULL "
                         "AND to_regclass('self_answer_check_reading') IS NOT NULL AS present")[0]["present"]:
            return []
        return self._all(
            "SELECT c.check_id, c.query, c.expected_op, c.expected_a, c.expected_b FROM self_answer_check c "
            "LEFT JOIN LATERAL (SELECT max(r.read_at) AS at FROM self_answer_check_reading r "
            "WHERE r.check_id = c.check_id) last ON true "
            "WHERE c.retired_at IS NULL AND c.refused IS NULL AND (last.at IS NULL OR last.at <= %s) "
            "ORDER BY last.at NULLS FIRST, c.written_at LIMIT %s", (read_before, limit))

    def insert_answer_check_reading(self, row: dict) -> None:
        self._all("INSERT INTO self_answer_check_reading (check_id, read_at, value, holds, unread_reason) "
                  "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING check_id",
                  (row["check_id"], row["read_at"], row["value"], row["holds"], row["unread_reason"]))

    def effects_of(self, action: str) -> list[dict]:
        return self._all("SELECT estimate_id, details, created_at FROM prediction_effect_estimate WHERE action = %s "
                         "ORDER BY created_at", (action,))

    def effect_exists(self, estimate_id: str) -> bool:
        return bool(self._all("SELECT 1 AS one FROM prediction_effect_estimate WHERE estimate_id = %s", (estimate_id,)))

    def named_finding_bets(self) -> list[dict]:
        """Every graded (not void) finding bet that named a belief, with when and where it first came back."""
        return self._all(
            "SELECT b.run_id, b.prior_ids, b.stated_p, b.returned_run_id, b.returned_at, b.returned_prior_ids, s.status, "
            "s.settled_at FROM curiosity_finding_bet b "
            "JOIN prediction_turn_self_bet s ON s.bet_id = 'curiosity.finding:' || b.run_id "
            "WHERE b.prior_ids IS NOT NULL AND s.status IN ('happened', 'not_happened')")

    def run_outcomes_since(self, since: datetime) -> list[dict]:
        return self._all("SELECT run_id, completed_at, per_prior FROM curiosity_run_outcomes WHERE completed_at > %s "
                         "ORDER BY completed_at", (since,))

    def finding_bet_naming(self, since: datetime) -> dict:
        """Of the bets placed since then: how many named a belief at all, and how many hold a link to a live one."""
        return self._all(
            "SELECT count(*) AS placed, count(*) FILTER (WHERE prior_ids IS NOT NULL OR prior_link_reason IS NOT NULL) "
            "AS named, count(prior_ids) AS linked FROM curiosity_finding_bet WHERE status = 'placed' AND placed_at >= %s",
            (since,))[0]

    def read_observable(self, sql: str, timeout_ms: int, refuse) -> tuple[list | None, str | None]:
        """Run one finding bet's observable as Orion's read role, inside READ ONLY, always rolled back.

        Its own connection, never the pool's, closed after the bet: nothing a query sets on its session can outlive
        it. ``sql`` is already checked (orion.curiosity.finding_bet.check_observable) and runs only in the wrapped
        form (finding_bet.wrapped: a subquery with LIMIT 2), sent as a prepared statement, so a second statement is
        refused by the server twice over. The EXPLAIN plan goes to ``refuse(plan)`` first; a reason stops the run.

        (rows, None) or (None, reason). Raises app.finding_bets.ReadUnavailable when the grader cannot read at all
        (the role cannot be taken, the connection fails): the bet waits. Any other error is the query's own (the
        bet is void). Boundary today: the login is the service's own; the session drops to orion_readonly with SET
        LOCAL ROLE. A dedicated orion_readonly login is the follow-up (PR report, Risks)."""
        import psycopg
        from psycopg.rows import dict_row

        from app.finding_bets import ReadUnavailable
        from orion.curiosity.finding_bet import wrapped

        query = wrapped(sql)
        try:
            # Not "orion-prediction". SET LOCAL ROLE does not change usename, so the
            # drift check would count this bet session as the writer. This name is
            # listed and not compared, because it is not a service directory.
            conn = psycopg.connect(self._conninfo, autocommit=True, row_factory=dict_row, connect_timeout=10,
                                   application_name="orion-prediction-finding-bet")
        except Exception as exc:  # noqa: BLE001
            raise ReadUnavailable(f"connect: {type(exc).__name__}: {exc}"[:200]) from exc
        try:
            with conn.transaction(force_rollback=True):
                conn.execute("SET TRANSACTION READ ONLY")
                conn.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                try:
                    with conn.transaction():   # a savepoint: a refused SET ROLE must not poison the outer block
                        conn.execute("SET LOCAL ROLE orion_readonly")
                except Exception as exc:  # noqa: BLE001
                    raise ReadUnavailable(f"role: {type(exc).__name__}: {exc}"[:200]) from exc
                # Orion's own login has this path; SET ROLE does not bring it. Without it a table Orion reads through
                # an orion_scope view (grammar_acts, harness_turn_trace) answers "permission denied" here.
                conn.execute("SET LOCAL search_path = orion_scope, public")
                plan_row = conn.execute("EXPLAIN (FORMAT JSON) " + query, prepare=True).fetchone()
                plan = next(iter(plan_row.values())) if isinstance(plan_row, dict) else plan_row
                reason = refuse(plan)
                if reason:
                    return None, reason
                return list(conn.execute(query, prepare=True).fetchall()), None
        except psycopg.errors.QueryCanceled:
            raise   # the statement timeout: the query's own outcome, so the bet is void
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            raise ReadUnavailable(f"{type(exc).__name__}: {exc}"[:200]) from exc
        finally:
            conn.close()

    def turn_self_bets(self, since: datetime, limit: int = 20000) -> list[dict]:
        """Turn self-bets only: a curiosity finding bet (faculty curiosity.finding) is a bet on the world, read
        separately by ``finding_bets_settled`` so it never enters a turn aggregate."""
        return self._all(f"SELECT {', '.join(TURN_SELF_BET_COLS)} FROM prediction_turn_self_bet "
                         "WHERE placed_at >= %s AND faculty <> 'curiosity.finding' "
                         "ORDER BY placed_at DESC LIMIT %s", (since, limit))

    def finding_bets_settled(self, since: datetime, limit: int = 5000) -> list[dict]:
        """Settled curiosity finding bets placed since ``since``, for their own block in the live summary, with
        the query and thread (curiosity_finding_register.nearest_ref) that calibration independence keys on."""
        if not self._all("SELECT to_regclass('public.curiosity_finding_bet') IS NOT NULL "
                         "AND to_regclass('public.curiosity_finding_register') IS NOT NULL AS ok")[0]["ok"]:
            return []
        cols = ", ".join(f"s.{c}" for c in TURN_SELF_BET_COLS)
        return self._all(f"SELECT {cols}, b.observable, COALESCE(r.nearest_ref, b.run_id) AS thread "
                         "FROM prediction_turn_self_bet s "
                         "LEFT JOIN curiosity_finding_bet b ON b.run_id = substr(s.correlation_id, 9) "
                         "LEFT JOIN curiosity_finding_register r ON r.run_id = b.run_id "
                         "WHERE s.placed_at >= %s AND s.faculty = 'curiosity.finding' "
                         "ORDER BY s.placed_at DESC LIMIT %s", (since, limit))

    # --- Act chain (app/act_chain.py; read-only, grammar_acts is orion-sql-writer's) ---------------
    def grammar_acts(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime, str]]:
        """(opened_at, created_at, verb) of Orion's acts opened in ``[start, end)``. ``created_at`` is
        when the row landed; act_chain uses it so a replay sees only what was known at each origin."""
        # Acts on a shadow signal (promise_kept until #3531, orion/grammar/promise_acts.py) are on the
        # ledger but not yet part of what Orion learns its own act rhythm from.
        rows = self._all("SELECT opened_at AS o, created_at AS c, verb AS v FROM grammar_acts "
                         "WHERE opened_at >= %s AND opened_at < %s AND verb IS NOT NULL "
                         f"AND COALESCE(signal_id, '') <> ALL (ARRAY[{SHADOW_ACT_SIGNALS_SQL}]) ORDER BY opened_at",
                         (start, end))
        return [(r["o"], r["c"], r["v"]) for r in rows]

    def act_chain_exists(self, origin: datetime) -> bool:
        return bool(self._all("SELECT 1 FROM prediction_act_chain_forecast WHERE origin = %s", (origin,)))

    def insert_act_chain(self, row: dict) -> str | None:
        cols = _ACT_CHAIN_ISSUE
        rows = self._all(f"INSERT INTO prediction_act_chain_forecast ({', '.join(cols)}) VALUES "
                         f"({', '.join('%s::jsonb' if c in _ACT_CHAIN_JSONB else '%s' for c in cols)}) "
                         "ON CONFLICT (forecast_id) DO NOTHING RETURNING forecast_id",
                         [_j(row[c]) if c in _ACT_CHAIN_JSONB else row[c] for c in cols])
        return rows[0]["forecast_id"] if rows else None

    def pending_act_chain(self, window_ended_before: datetime) -> list[dict]:
        return self._all("SELECT forecast_id, origin, window_end, served, probs FROM prediction_act_chain_forecast "
                         "WHERE settled_at IS NULL AND window_end <= %s ORDER BY origin", (window_ended_before,))

    def settle_act_chain(self, forecast_id: str, observed: str, n_acts: int, surprise: float, excess: float,
                         now: datetime) -> int:
        return len(self._all("UPDATE prediction_act_chain_forecast SET observed = %s, n_acts = %s, surprise = %s, "
                             "excess = %s, settled_at = %s WHERE forecast_id = %s AND settled_at IS NULL "
                             "RETURNING forecast_id", (observed, n_acts, surprise, excess, now, forecast_id)))

    def act_chain_rows(self, since: datetime, settled_only: bool) -> list[dict]:
        where = "origin >= %s" + (" AND settled_at IS NOT NULL" if settled_only else "")
        return self._all(f"SELECT {', '.join(ACT_CHAIN_COLS)} FROM prediction_act_chain_forecast WHERE {where} "
                         "ORDER BY origin", (since,))

    # --- Juniper reachable (manual_migration_prediction_reachable_forecast_v1.sql) -----------------
    def juniper_messages(self, start: datetime, end: datetime) -> list[datetime]:
        """Times of Juniper's messages in ``[start, end)``, read-only (chat_message is the hub's)."""
        rows = self._all(f"SELECT timestamp AS t FROM chat_message WHERE {JUNIPER_MESSAGE_SQL} "
                         "AND timestamp >= %s AND timestamp < %s ORDER BY timestamp", (start, end))
        return [r["t"] for r in rows]

    def juniper_claude_typed(self, start: datetime, end: datetime) -> list[tuple[datetime, int]]:
        """(window_until, message_count) of Juniper's own typed Claude Code messages, windows ending in
        ``[start, end)``. Written by orion-cocreation-signals; read-only here."""
        rows = self._all("SELECT window_until AS t, message_count AS n FROM juniper_affective_state_log "
                         "WHERE message_count > 0 AND window_until >= %s AND window_until < %s ORDER BY window_until",
                         (start, end))
        return [(r["t"], int(r["n"])) for r in rows]

    def juniper_typing_coverage(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        """(window_since, window_until) of every typing-log row, zero counts included: the spans the
        producer actually read. Gaps = producer absent (before 2026-08-14) or down."""
        rows = self._all("SELECT window_since AS a, window_until AS b FROM juniper_affective_state_log "
                         "WHERE window_until > %s AND window_since < %s ORDER BY window_since", (start, end))
        return [(r["a"], r["b"]) for r in rows]

    def juniper_hub_minutes(self, start: datetime, end: datetime) -> list[datetime]:
        """Start times of minutes Juniper had the Hub open and in view, in ``[start, end)``, any client.
        hub_attention_minute is written by orion-hub (#3179); read-only here."""
        rows = self._all("SELECT DISTINCT minute AS t FROM hub_attention_minute WHERE minute >= %s AND minute < %s "
                         "ORDER BY minute", (start, end))
        return [r["t"] for r in rows]

    def orion_outreach_times(self, start: datetime, end: datetime) -> list[datetime]:
        """Times of Orion's unsolicited messages to Juniper in ``[start, end)``, read-only."""
        rows = self._all(f"SELECT timestamp AS t FROM chat_message WHERE {ORION_OUTREACH_SQL} "
                         "AND timestamp >= %s AND timestamp < %s ORDER BY timestamp", (start, end))
        return [r["t"] for r in rows]

    def juniper_hub_since(self) -> datetime | None:
        """First minute the Hub attention sensor recorded (None = no rows yet)."""
        rows = self._all("SELECT min(minute) AS t FROM hub_attention_minute")
        return rows[0]["t"] if rows else None

    def reachable_exists(self, origin: datetime) -> bool:
        return bool(self._all("SELECT 1 FROM prediction_reachable_forecast WHERE origin = %s", (origin,)))

    def insert_reachable(self, row: dict) -> str | None:
        cols = REACHABLE_COLS
        rows = self._all(f"INSERT INTO prediction_reachable_forecast ({', '.join(cols)}) VALUES "
                         f"({', '.join('%s::jsonb' if c in REACHABLE_JSONB else '%s' for c in cols)}) "
                         "ON CONFLICT (forecast_id) DO NOTHING RETURNING forecast_id",
                         [_j(row.get(c)) if c in REACHABLE_JSONB else row[c] for c in cols])
        return rows[0]["forecast_id"] if rows else None

    def pending_reachable(self, window_ended_before: datetime) -> list[dict]:
        return self._all("SELECT forecast_id, origin, window_end FROM prediction_reachable_forecast "
                         "WHERE settled_at IS NULL AND window_end <= %s ORDER BY origin", (window_ended_before,))

    def settle_reachable(self, forecast_id: str, happened: bool, n: int, now: datetime) -> int:
        return len(self._all("UPDATE prediction_reachable_forecast SET happened = %s, n_in_window = %s, "
                             "settled_at = %s WHERE forecast_id = %s AND settled_at IS NULL RETURNING forecast_id",
                             (happened, n, now, forecast_id)))

    def reachable_rows(self, since: datetime, settled_only: bool) -> list[dict]:
        where = "origin >= %s" + (" AND settled_at IS NOT NULL" if settled_only else "")
        return self._all(f"SELECT {', '.join(REACHABLE_COLS)} FROM prediction_reachable_forecast WHERE {where} "
                         "ORDER BY origin", (since,))

    # --- power-bill bet (manual_migration_prediction_bill_forecast_v1.sql) ------------------------
    def energy_intervals(self, since: datetime) -> list[dict]:
        """Metered hours (``energy_usage_interval``) starting at or after ``since``, read-only. The newest
        retrieval wins a re-delivered hour, as in the ledger."""
        cols = ", ".join(ENERGY_INTERVAL_COLS)
        return self._read_only(f"SELECT DISTINCT ON (usage_point_id, interval_start) {cols} FROM energy_usage_interval "
                               "WHERE interval_start >= %s ORDER BY usage_point_id, interval_start, retrieved_at DESC",
                               (since,), ENERGY_READ_TIMEOUT_MS)

    def energy_bills(self) -> list[dict]:
        """Every RMP bill (``energy_bill_actual``), read-only."""
        return self._read_only(f"SELECT {', '.join(ENERGY_BILL_COLS)} FROM energy_bill_actual ORDER BY retrieved_at",
                               (), ENERGY_READ_TIMEOUT_MS)

    def bill_bet_dates(self, usage_point_id: str) -> set:
        rows = self._all("SELECT bet_date FROM prediction_bill_forecast WHERE usage_point_id = %s", (usage_point_id,))
        return {r["bet_date"] for r in rows}

    def insert_bill_bet(self, row: dict) -> str | None:
        cols = BILL_BET_COLS
        rows = self._all(f"INSERT INTO prediction_bill_forecast ({', '.join(cols)}) VALUES "
                         f"({', '.join('%s::jsonb' if c == 'range_inputs' else '%s' for c in cols)}) "
                         "ON CONFLICT DO NOTHING RETURNING bet_id",
                         [_j(row[c]) if c == "range_inputs" else row[c] for c in cols])
        return rows[0]["bet_id"] if rows else None

    def pending_bill_bets(self) -> list[dict]:
        return self._all(f"SELECT {', '.join(BILL_BET_COLS)} FROM prediction_bill_forecast WHERE settled_at IS NULL "
                         "ORDER BY as_of")

    def settle_bill_bet(self, bet_id: str, fields: dict) -> int:
        sets = ", ".join(f"{c} = %s" for c in BILL_SETTLE_COLS)
        return len(self._all(f"UPDATE prediction_bill_forecast SET {sets} WHERE bet_id = %s AND settled_at IS NULL "
                             "RETURNING bet_id", [fields[c] for c in BILL_SETTLE_COLS] + [bet_id]))

    def regrade_bill_bet(self, bet_id: str, fields: dict, entry: dict) -> int:
        """Overwrite one settled grade after a corrected bill and append what it replaced to ``regrades``."""
        sets = ", ".join(f"{c} = %s" for c in BILL_SETTLE_COLS)
        return len(self._all(f"UPDATE prediction_bill_forecast SET {sets}, "
                             "regrades = COALESCE(regrades, '[]'::jsonb) || jsonb_build_array(%s::jsonb) "
                             "WHERE bet_id = %s AND settled_at IS NOT NULL RETURNING bet_id",
                             [fields[c] for c in BILL_SETTLE_COLS] + [_j(entry), bet_id]))

    def bill_bet_rows(self, since: datetime) -> list[dict]:
        return self._all(f"SELECT {', '.join(BILL_BET_COLS + BILL_SETTLE_COLS)} FROM prediction_bill_forecast "
                         "WHERE as_of >= %s ORDER BY as_of", (since,))

    def get_action_bet(self, bet_id: str) -> dict | None:
        rows = self._all("SELECT * FROM prediction_action_bet WHERE bet_id = %s", (bet_id,))
        return self._bet(rows[0]) if rows else None

    def supports_ways_columns(self) -> bool:
        """True once manual_migration_prediction_action_bet_ways_v1 has added expires_at/prior/settled_by/prompted."""
        if getattr(self, "_has_ways_cols", False):
            return True
        rows = self._all(
            "SELECT count(*) AS n FROM information_schema.columns "
            "WHERE table_name = 'prediction_action_bet' AND column_name = ANY(%s)",
            (sorted(_ACTION_BET_WAYS_EXTRA),),
        )
        if rows and int(rows[0].get("n") or 0) >= len(_ACTION_BET_WAYS_EXTRA):
            self._has_ways_cols = True
        return bool(getattr(self, "_has_ways_cols", False))

    def insert_action_bet(self, row: dict) -> dict | None:
        """Insert once by bet_id; None when a row with that id already exists (the caller reads it)."""
        allowed = ACTION_BET_COLS if self.supports_ways_columns() else ACTION_BET_BASE_COLS
        cols = [c for c in allowed if c in row]
        sql = (f"INSERT INTO prediction_action_bet ({', '.join(cols)}) VALUES "
               f"({', '.join('%s::jsonb' if c in _ACTION_BET_JSONB else '%s' for c in cols)}) "
               "ON CONFLICT (bet_id) DO NOTHING RETURNING *")
        # A missing shadow is SQL NULL, not jsonb 'null' (so WHERE shadow IS NULL finds it).
        rows = self._all(sql, [(_j(row[c]) if c in _ACTION_BET_JSONB and row[c] is not None else
                                None if c in _ACTION_BET_JSONB else row[c]) for c in cols])
        return self._bet(rows[0]) if rows else None

    def settle_action_bet(self, bet_id: str, result: str, outcome: str, detail: dict, now: datetime,
                          *, settled_by: str | None = None) -> dict | None:
        """Open -> settled only; None when the bet is unknown or already settled."""
        if settled_by is not None and self.supports_ways_columns():
            rows = self._all("UPDATE prediction_action_bet SET result = %s, outcome = %s, detail = %s::jsonb, "
                             "settled_at = %s, settled_by = %s WHERE bet_id = %s AND result IS NULL RETURNING *",
                             (result, outcome, _j(detail), now, settled_by, bet_id))
        else:
            rows = self._all("UPDATE prediction_action_bet SET result = %s, outcome = %s, detail = %s::jsonb, "
                             "settled_at = %s WHERE bet_id = %s AND result IS NULL RETURNING *",
                             (result, outcome, _j(detail), now, bet_id))
        return self._bet(rows[0]) if rows else None

    def expire_action_bets(self, placed_before: datetime, now: datetime, outcome: str) -> list[str]:
        if self.supports_ways_columns():
            rows = self._all("UPDATE prediction_action_bet SET result = 'void', outcome = %s, settled_at = %s "
                             "WHERE result IS NULL AND ((expires_at IS NOT NULL AND expires_at < %s) "
                             "OR (expires_at IS NULL AND placed_at < %s)) RETURNING bet_id",
                             (outcome, now, now, placed_before))
        else:
            rows = self._all("UPDATE prediction_action_bet SET result = 'void', outcome = %s, settled_at = %s "
                             "WHERE result IS NULL AND placed_at < %s RETURNING bet_id", (outcome, now, placed_before))
        return [r["bet_id"] for r in rows]

    # A forgotten place of the car's house map. A car bet's place is "<place_id>|<way>". starts_with, not LIKE: an id
    # may hold _ or %. The body is written in the SQL, so no caller can reach another body's bets.
    _CAR_PLACE = "body = 'car' AND domain = %s AND starts_with(place, %s)"

    def count_car_place_bets(self, domain: str, place_id: str) -> int:
        rows = self._all(f"SELECT count(*) AS n FROM prediction_action_bet WHERE {self._CAR_PLACE}",
                         (domain, f"{place_id}|"))
        return int(rows[0]["n"])

    def delete_car_place_bets(self, domain: str, place_id: str) -> int:
        return len(self._all(f"DELETE FROM prediction_action_bet WHERE {self._CAR_PLACE} RETURNING bet_id",
                             (domain, f"{place_id}|")))

    def _bet_where(self, domain: str | None, body: str | None, session_id: str | None = None) -> tuple[list, list]:
        where, args = [], []
        for col, val in (("domain", domain), ("body", body), ("session_id", session_id)):
            if val is not None:
                where.append(f"{col} = %s")
                args.append(val)
        return where, args

    def settled_action_bets(self, domain: str | None = None, body: str | None = None, limit: int = 5000) -> list[dict]:
        """Most recent settled success/failure bets (the grading + verdict input)."""
        where, args = self._bet_where(domain, body)
        where.append(_SETTLED)
        cols = ("bet_id, session_id, placed_at, skill, p, p_baseline, counts, result, shadow, prior"
                if self.supports_ways_columns()
                else "bet_id, session_id, placed_at, skill, p, p_baseline, counts, result, shadow")
        return self._all(f"SELECT {cols} FROM prediction_action_bet WHERE {' AND '.join(where)} "
                         "ORDER BY settled_at DESC LIMIT %s", (*args, limit))

    def action_bets(self, domain: str | None = None, body: str | None = None, session_id: str | None = None,
                    limit: int = 20) -> list[dict]:
        """A session's bets oldest first; otherwise the newest first."""
        where, args = self._bet_where(domain, body, session_id)
        sql = "SELECT * FROM prediction_action_bet"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY placed_at" + ("" if session_id is not None else " DESC") + ", bet_id LIMIT %s"
        return [self._bet(r) for r in self._all(sql, (*args, limit))]

    def action_bet_status(self, domain: str | None, body: str | None, since: datetime,
                          never_settled: str = "never_settled") -> dict:
        where, args = self._bet_where(domain, body)
        sql = ("SELECT count(*) FILTER (WHERE result IS NULL) AS open, "
               "count(*) FILTER (WHERE result = 'void' AND outcome = %s AND settled_at >= %s) AS never_settled, "
               "count(*) FILTER (WHERE result = 'void' AND settled_at >= %s) AS void, "
               "count(*) FILTER (WHERE result IN ('success', 'failure') AND settled_at >= %s) AS settled "
               "FROM prediction_action_bet")
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = self._all(sql, (never_settled, since, since, since, *args))
        r = rows[0] if rows else {}
        return {k: int(r.get(k) or 0) for k in ("open", "never_settled", "void", "settled")}

    # --- The walkway by parts of the day (app/street_bands.py) -----------------------------------------
    def street_arrivals(self, stream_id: str, label: str, since: datetime, until: datetime,
                        gap_sec: float) -> list[datetime]:
        """First moments ``label`` is in view after ``gap_sec`` without it. The read starts one gap early, so
        something already in view at ``since`` is not an arrival. The detector sometimes joins two names into one
        key ("vehicle mail truck"), so ``label`` counts when its words are in the key."""
        rows = self._read_only(
            "SELECT observed_at FROM (SELECT observed_at, lag(observed_at) OVER (ORDER BY observed_at) AS prev "
            "FROM vision_scene_inventory WHERE stream_id = %s AND observed_at >= %s AND observed_at < %s "
            "AND EXISTS (SELECT 1 FROM jsonb_each_text(counts) c WHERE strpos(' ' || c.key || ' ', ' ' || %s || ' ') > 0 "
            "AND c.value::numeric > 0)) q "
            "WHERE observed_at >= %s AND (prev IS NULL OR observed_at - prev > make_interval(secs => %s)) "
            "ORDER BY observed_at",
            (stream_id, since - timedelta(seconds=gap_sec), until, label, since, gap_sec), STREET_BANDS_READ_TIMEOUT_MS)
        return [r["observed_at"] for r in rows]

    def street_watch_minutes(self, stream_id: str, since: datetime, until: datetime) -> dict[datetime, int]:
        """UTC hour -> minutes in it with at least one frame."""
        rows = self._read_only(
            "SELECT date_trunc('hour', m) AS hour, count(*) AS minutes FROM (SELECT DISTINCT "
            "date_trunc('minute', observed_at AT TIME ZONE 'UTC') AS m FROM vision_scene_inventory "
            "WHERE stream_id = %s AND observed_at >= %s AND observed_at < %s AND frame_count > 0) q GROUP BY 1",
            (stream_id, since, until), STREET_BANDS_READ_TIMEOUT_MS)
        return {r["hour"].replace(tzinfo=timezone.utc): int(r["minutes"]) for r in rows}

    def street_bands_stated(self, stream_id: str, day: Any) -> set[tuple[str, int]]:
        return {(r["subject"], r["band_start"]) for r in self._all(
            "SELECT subject, band_start FROM street_band_forecast WHERE stream_id = %s AND local_date = %s",
            (stream_id, day))}

    def put_street_bands(self, rows: list[dict]) -> int:
        """Written once: a row that is already there keeps its first statement."""
        n = 0
        for r in rows:
            n += len(self._all(
                f"INSERT INTO street_band_forecast ({', '.join(r)}) VALUES ({', '.join(['%s'] * len(r))}) "
                "ON CONFLICT (forecast_id) DO NOTHING RETURNING forecast_id", list(r.values())))
        return n

    def street_bands_due(self, ended_by: datetime) -> list[dict]:
        return self._all("SELECT forecast_id, subject, window_start, window_end, p, count_low, count_high "
                         "FROM street_band_forecast WHERE status = 'open' AND window_end <= %s "
                         "ORDER BY window_end, subject LIMIT 500", (ended_by,))

    def score_street_band(self, forecast_id: str, *, status: str, actual_count: int, coverage: float,
                          in_range: bool | None, scored_at: datetime) -> bool:
        return bool(self._all(
            "UPDATE street_band_forecast SET status = %s, actual_count = %s, coverage = %s, in_range = %s, "
            "scored_at = %s WHERE forecast_id = %s AND status = 'open' RETURNING forecast_id",
            (status, actual_count, coverage, in_range, scored_at, forecast_id)))

    def street_band_outcomes(self, since: datetime, until: datetime | None = None,
                             stream_id: str = "walkway") -> list[dict]:
        """Graded bands in the shape of ``street_rhythm_outcomes``, for the same surprise."""
        sql = ("SELECT 'street_band_forecast:' || forecast_id AS expectation_id, stream_id, 'band:' || subject AS "
               "subject_key, window_start, window_end, p AS confidence, status, scored_at, "
               "NULL::timestamptz AS last_seen_before, NULL::timestamptz AS first_seen_before "
               "FROM street_band_forecast WHERE stream_id = %s AND status IN ('met', 'missed', 'unscorable') "
               "AND scored_at >= %s")
        args: list = [stream_id, since]
        if until is not None:
            sql += " AND scored_at < %s"
            args.append(until)
        return self._read_only(sql + " ORDER BY scored_at, forecast_id", args, STREET_RHYTHM_READ_TIMEOUT_MS)

    # --- Street rhythm surprise (app/street_rhythm.py; read-only, vision_* are orion-sql-writer's) -----
    # Kept in its own block, apart from the Juniper-reachable reads.
    def street_rhythm_outcomes(self, since: datetime, until: datetime | None = None,
                               stream_id: str = "walkway") -> list[dict]:
        """Closed walkway rhythm expectations scored in ``[since, until)`` (vision_percept_expectation),
        oldest first, with each individual subject's latest and earliest sighting START before the
        window opened (``last_seen_before`` / ``first_seen_before``; None for a label subject or a key
        with no earlier sighting). Stationary sightings (a parked car) do not count, the same rule the
        forecaster fits on (vision_rhythm.py), so a parked key cannot stay "fresh". The stale-key rule in app/street_rhythm.py reads those two."""
        sql = ("SELECT e.expectation_id, e.stream_id, e.subject_key, e.window_start, e.window_end, "
               "e.confidence, e.status, e.scored_at, s.last_seen_before, s.first_seen_before "
               "FROM vision_percept_expectation e "
               "LEFT JOIN LATERAL (SELECT max(v.started_at) AS last_seen_before, "
               "min(v.started_at) AS first_seen_before FROM vision_individual_sighting v "
               "WHERE e.subject_key LIKE 'individual:%%' "
               "AND v.individual_id = substr(e.subject_key, 12) AND v.started_at < e.window_start "
               "AND NOT v.stationary) s ON true "
               "WHERE e.stream_id = %s AND e.status IN ('met', 'missed', 'unscorable') "
               "AND e.scored_at >= %s")
        args: list = [stream_id, since]
        if until is not None:
            sql += " AND e.scored_at < %s"
            args.append(until)
        return self._read_only(sql + " ORDER BY e.scored_at, e.expectation_id", args, STREET_RHYTHM_READ_TIMEOUT_MS)
