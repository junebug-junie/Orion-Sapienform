"""Wide Layer 1 channel load for causal geometry (Patch 3).

Extracted from `scripts/whole_body_structure_replay.py` so the live engine/producer
and the replay eval share one fetch. Body pressures, bus `channel_counts` from
`bus_traffic_rollup_5m`, cognition counts, and world counts.

Surprise is time-of-day residual over the previous 14 days
(`orion.substrate.whole_body_structure.tod_residuals`). Forecast-miss residuals for
scored series are UNVERIFIED: no thin hook maps `prediction_forecast` series ids onto
these channel names, so Layer 1 uses TOD only.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from orion.substrate.causal_geometry_engine import (
    BUCKET_SECONDS,
    ChannelSeries,
    DEFAULT_BIOMETRICS_NODE,
)
from orion.substrate.causal_geometry_links import members_by_name
from orion.substrate.whole_body_structure import (
    MIN_PRESENCE,
    PROFILE_DAYS,
    merge_named_copies,
    select_channels,
    tod_residuals,
)

# Bus channels whose payload orion-biometrics computes from body sensors alone, so they are body,
# not mind, though their names do not start with "orion:biometrics" (Orion's review of PR #4846):
# - orion:telemetry:biometrics: TELEMETRY_PUBLISH_CHANNEL, services/orion-biometrics/app/settings.py
# - orion:spark:signal: SPARK_SIGNAL_CHANNEL; intensity = the cluster "strain" composite,
#   services/orion-biometrics/app/main.py (the SparkSignalV1 after the cluster publish). Only half
#   of it: see TWO_SIDED_BUS_CHANNELS.
# Live 12-09, filing them as mind put one organ on both sides of body-mind coupling.
BIOMETRICS_DERIVED_BUS_CHANNELS = frozenset({"orion:telemetry:biometrics", "orion:spark:signal"})

# Channels (as loaded, with the bus: prefix) that body-mind coupling leaves out, because a body
# service and a mind service both send them. orion-equilibrium-service sends 5,736 of the 11,475
# orion:spark:signal messages a day and also sends orion:equilibrium:snapshot, so its own clock read
# as body and mind moving together (issue #5650, Juniper's choice 2026-12-22). Layer 1 keeps them.
TWO_SIDED_BUS_CHANNELS = frozenset({"bus:orion:spark:signal"})


def bus_channel_group(channel: str) -> str:
    """Body when orion-biometrics computes the channel from body sensors, else mind."""
    if channel.startswith("orion:biometrics") or channel in BIOMETRICS_DERIVED_BUS_CHANNELS:
        return "body"
    return "mind"


# Per-query cap on the wide loader. Ten queries over ~21 days; pairwise scoring
# has its own 30-minute deadline. This does not cancel an abandoned
# `asyncio.to_thread` worker — it only stops a single stuck SQL statement.
LOADER_STATEMENT_TIMEOUT_MS = 120_000

# Loader SQL the live path actually runs. Tests pin these strings so a column
# rename cannot silently degrade to `causal_geometry_production_cycle_measurement_failed`.
SQL_BIOMETRICS = (
    "SELECT timestamp::timestamptz, pressures FROM orion_biometrics_summary "
    "WHERE node = %s AND timestamp::timestamptz >= %s"
)
SQL_BUS_ROLLUP = (
    "SELECT bucket_start, channel_counts, partial FROM bus_traffic_rollup_5m "
    "WHERE bucket_start >= %s"
)
SQL_SALIENCE = "SELECT created_at FROM attention_salience_trace WHERE created_at >= %s"
SQL_GRAMMAR_ACTS = "SELECT opened_at, actor FROM grammar_acts WHERE opened_at >= %s"
SQL_TURNS = (
    "SELECT min(ts), correlation_id FROM cockpit_turn_sighting WHERE ts >= %s "
    "GROUP BY correlation_id"
)
SQL_CURIOSITY = "SELECT completed_at FROM curiosity_run_outcomes WHERE completed_at >= %s"
SQL_CHAT_USER = "SELECT timestamp FROM chat_message WHERE role = 'user' AND timestamp >= %s"
SQL_VISION = (
    "SELECT created_at, stream_id, event_type FROM vision_events WHERE created_at >= %s"
)
SQL_HUB_BEATS = "SELECT minute, beats FROM hub_attention_minute WHERE minute >= %s"
SQL_COOLING = (
    "SELECT ts, cooling_watts FROM home_cooling_sample WHERE ts >= %s "
    "AND cooling_watts IS NOT NULL AND NOT coalesce(stale, false)"
)
LOADER_SQL = (
    SQL_BIOMETRICS,
    SQL_BUS_ROLLUP,
    SQL_SALIENCE,
    SQL_GRAMMAR_ACTS,
    SQL_TURNS,
    SQL_CURIOSITY,
    SQL_CHAT_USER,
    SQL_VISION,
    SQL_HUB_BEATS,
    SQL_COOLING,
)


def bucket_index(ts: datetime) -> int:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return int(ts.timestamp() // BUCKET_SECONDS)


def load(
    uri: str,
    since: datetime,
    *,
    until: datetime | None = None,
    biometrics_node: str = DEFAULT_BIOMETRICS_NODE,
) -> tuple[np.ndarray, list[str], dict[str, str], np.ndarray, dict[str, int]]:
    """Return (values (T, n), names, group per name, bucket index (T,), source row counts)."""
    import psycopg2

    sums: dict[str, dict[int, float]] = {}
    cnts: dict[str, dict[int, int]] = {}
    group: dict[str, str] = {}
    counted: set[str] = set()
    rows_seen: dict[str, int] = {}

    def add(name: str, grp: str, b: int, v: float, *, count: bool = False) -> None:
        group[name] = grp
        if count:
            counted.add(name)
        sums.setdefault(name, {})
        cnts.setdefault(name, {})
        sums[name][b] = sums[name].get(b, 0.0) + v
        cnts[name][b] = cnts[name].get(b, 0) + 1

    conn = psycopg2.connect(uri)
    bus_ok: set[int] = set()
    try:
        cur = conn.cursor()
        cur.execute(f"SET statement_timeout = {int(LOADER_STATEMENT_TIMEOUT_MS)}")

        cur.execute(SQL_BIOMETRICS, (biometrics_node, since))
        rows = cur.fetchall()
        rows_seen["orion_biometrics_summary"] = len(rows)
        for ts, pressures in rows:
            for k, v in (pressures or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    add(f"body:{k}", "body", bucket_index(ts), float(v))

        cur.execute(SQL_BUS_ROLLUP, (since,))
        rows = cur.fetchall()
        rows_seen["bus_traffic_rollup_5m"] = len(rows)
        bus_rows = []
        for ts, counts, partial in rows:
            if partial:
                continue
            b = bucket_index(ts)
            bus_ok.add(b)
            bus_rows.append((b, counts or {}))
        bus_names = sorted({k for _, c in bus_rows for k in c})
        for b, c in bus_rows:
            for k in bus_names:
                add(f"bus:{k}", bus_channel_group(k), b, float(np.log1p(c.get(k, 0))))

        def counts_query(sql: str, label: str, grp: str, name_fn: Any) -> None:
            cur.execute(sql, (since,))
            rows = cur.fetchall()
            rows_seen[label] = len(rows)
            for row in rows:
                add(name_fn(row), grp, bucket_index(row[0]), 1.0, count=True)

        counts_query(SQL_SALIENCE, "attention_salience_trace", "mind", lambda r: "mind:salience_traces")
        counts_query(SQL_GRAMMAR_ACTS, "grammar_acts", "mind", lambda r: f"mind:act:{r[1]}")
        counts_query(SQL_TURNS, "cockpit_turn_sighting", "mind", lambda r: "mind:turns")
        counts_query(SQL_CURIOSITY, "curiosity_run_outcomes", "mind", lambda r: "mind:curiosity_runs")
        counts_query(SQL_CHAT_USER, "chat_message(user)", "world", lambda r: "world:juniper_messages")
        counts_query(SQL_VISION, "vision_events", "world", lambda r: f"world:vision:{r[1]}:{r[2]}")

        cur.execute(SQL_HUB_BEATS, (since,))
        rows = cur.fetchall()
        rows_seen["hub_attention_minute"] = len(rows)
        for ts, beats in rows:
            add("world:hub_attention_beats", "world", bucket_index(ts), float(beats or 0), count=True)

        cur.execute(SQL_COOLING, (since,))
        rows = cur.fetchall()
        rows_seen["home_cooling_sample"] = len(rows)
        for ts, w in rows:
            add("world:cooling_watts", "world", bucket_index(ts), float(w))
    finally:
        conn.close()

    b0 = bucket_index(since)
    end = until or datetime.now(timezone.utc)
    b1 = bucket_index(end) - 1
    if b1 < b0:
        empty_idx = np.arange(0)
        return np.zeros((0, 0)), [], {}, empty_idx, rows_seen
    idx = np.arange(b0, b1 + 1)
    names = sorted(sums)
    x = np.full((len(idx), len(names)), np.nan)
    for j, name in enumerate(names):
        s, c = sums[name], cnts[name]
        is_count = name in counted
        col = np.zeros(len(idx)) if is_count else np.full(len(idx), np.nan)
        for b, v in s.items():
            if b0 <= b <= b1:
                col[b - b0] = v if is_count else v / c[b]
        if name.startswith("bus:"):
            missing = np.array([b not in bus_ok for b in idx])
            col[missing] = np.nan
        x[:, j] = col
    return x, names, group, idx, rows_seen


def matrix_to_channel_series(
    values: np.ndarray,
    idx: np.ndarray,
    names: list[str],
    *,
    bucket_seconds: int = BUCKET_SECONDS,
) -> ChannelSeries:
    """Finite cells become (timestamp, value) points. Empty channels are omitted."""
    channels: ChannelSeries = {}
    values = np.asarray(values, dtype=float)
    idx = np.asarray(idx, dtype=np.int64)
    for j, name in enumerate(names):
        pts: list[tuple[datetime, float]] = []
        col = values[:, j]
        for t, b in enumerate(idx):
            v = col[t]
            if np.isfinite(v):
                pts.append((datetime.fromtimestamp(int(b) * bucket_seconds, tz=timezone.utc), float(v)))
        if pts:
            channels[name] = pts
    return channels


def fetch_surprise_channels(
    postgres_uri: str,
    window_start: datetime,
    window_end: datetime,
    *,
    biometrics_node: str = DEFAULT_BIOMETRICS_NODE,
) -> tuple[ChannelSeries, dict[str, int], dict[str, list[str]]]:
    """Load the wide channel set, convert to 14-day TOD surprise, keep the window.

    Drops channels that are missing in more than 10% of the window or are constant
    after residualizing. Then merges near-exact copies the same way the Patch 2
    replay does (`merge_named_copies`), so bus request/reply plumbing is one channel
    instead of a fake lead. The third value maps each merged name to its members, so the
    message-link check (issue #4869) can test every copy. Forecast-miss substitution is UNVERIFIED (TOD only).
    """
    since = window_start - timedelta(days=PROFILE_DAYS)
    values, names, group, idx, counts = load(
        postgres_uri, since, until=window_end, biometrics_node=biometrics_node
    )
    if values.size == 0 or not names:
        return {}, counts, {}
    residuals = tod_residuals(values, idx)
    b0 = bucket_index(window_start)
    b1 = bucket_index(window_end)
    mask = (idx >= b0) & (idx <= b1)
    window_x = residuals[mask]
    window_idx = idx[mask]
    if window_x.size == 0:
        return {}, counts, {}
    present = np.isfinite(window_x).mean(axis=0) >= MIN_PRESENCE
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(window_x, axis=0)
    for j, name in enumerate(names):
        src = name.split(":", 1)[0] if ":" in name else "other"
        if not bool(present[j]):
            key = f"meta:dropped_missing:{src}"
            counts[key] = counts.get(key, 0) + 1
        elif not (float(sd[j]) > 0):
            key = f"meta:dropped_constant:{src}"
            counts[key] = counts.get(key, 0) + 1
    keep = select_channels(window_x)
    if keep.size == 0:
        return {}, counts, {}
    kept_names = [names[int(j)] for j in keep]
    kept_group = {name: group[name] for name in kept_names if name in group}
    merged_x, merged_names, _merged_group, merge_info = merge_named_copies(
        window_x[:, keep], kept_names, kept_group
    )
    counts["meta:channels_before_copy_merge"] = int(merge_info["before"])
    counts["meta:channels_after_copy_merge"] = int(merge_info["after"])
    counts["meta:copy_groups_merged"] = len(merge_info["groups"])  # type: ignore[arg-type]
    channels = matrix_to_channel_series(merged_x, window_idx, merged_names)
    members = members_by_name(merged_names, merge_info["groups"])  # type: ignore[arg-type]
    return channels, counts, members
