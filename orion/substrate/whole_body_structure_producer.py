"""Hourly Layer 2 producer (causal geometry Patch 4, issue #3291).

Run from ``services/orion-field-digester/app/worker.py``'s ``_structure_producer_loop``. Each
cycle loads 30 days (the same loader Layer 1 uses,
``causal_geometry_channels.load``), turns it into surprise, computes the two kept features over the
last 24 h against 20 shifted copies, and publishes one ``WholeBodyStructureV1`` on
``orion:causal_geometry:structure``. orion-sql-writer stores it in ``whole_body_structure_hourly``;
orion-hub shows it at ``/api/causal-geometry/structure``.

After the current hour, the same loop scores one older hour (issue #4886): the oldest missing
hour in the last 48 h, or else the oldest hour that was published degraded. A degraded hour is
published again only when the new row is clean. sql-writer then replaces that one row, and it
also replaces a clean row when the new one is missing fewer buckets. A hour this process could
not publish is left alone for six hours, then tried once more.

Display only: nothing in attention, curiosity or prompts reads this (spec non-goal until a
feature passes the metric gate for wiring).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import numpy as np

from orion.metrics.coupling_rules import (
    BODY_CHANNEL_PREFIX,
    BUCKETS_PER_DAY,
    LOAD_DAYS,
    MIN_PRESENCE,
    TWO_SIDED_BUS_CHANNELS,
    WINDOW_MIN_PRESENCE,
)
from orion.schemas.causal_geometry import (
    STRUCTURE_PUBLISHED_DEGRADED_KEY,
    StructureFeatureV1,
    StructurePairV1,
    WholeBodyStructureV1,
    structure_row_degraded,
)
from orion.substrate import whole_body_structure as wbs
from orion.substrate import whole_body_structure_live as live
from orion.substrate.causal_geometry_bus_publish import publish_structure
from orion.substrate.causal_geometry_channels import bucket_index, load
from orion.substrate.causal_geometry_engine import DEFAULT_BIOMETRICS_NODE
from orion.substrate.causal_geometry_links import LINK_UNKNOWN, ChannelLinks, load_links_twice

logger = logging.getLogger(__name__)

STRUCTURE_SEED = 3290  # replay seed; each hour offsets it by its bucket so draws differ hour to hour
# Wall-clock cap for one cycle (load ~15 s, math ~seconds), enforced by the worker's wait_for.
# A timed-out thread keeps running (to_thread cannot cancel it) and may later overwrite the
# worker's "timeout" record with its own result; that is harmless.
STRUCTURE_TIMEOUT_SECONDS = 10 * 60
# How far back a restart or a degraded publish can be repaired. One hour per cycle.
BACKLOG_HOURS = 48
# A hour that stayed degraded is not loaded again until this many hours have passed.
# One permanently bad hour used to reload 30 days on every cycle.
BACKLOG_RETRY_HOURS = 6
# One attempt at the one-day link read (0.8 s warm), tried twice: at most 4 of the cycle's 10 minutes.
LINK_BUDGET_SEC = 120.0
# On every body-mind row, so a reader of the series can see where the level stepped down (issue #5650).
LEFT_OUT_NOTE = (
    "body_mind_coupling leaves out " + ", ".join(sorted(TWO_SIDED_BUS_CHANNELS)) + ", which carry both body and mind "
    "messages (issue #5650, issue #5674). A scored row without exactly this note counts other channels: do not compare "
    "across the change"
)


def hour_floor(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    return ts.replace(minute=0, second=0, microsecond=0)


@dataclass(frozen=True)
class StoredStructureHour:
    window_end: datetime
    source_row_counts: dict[str, Any]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class StructureHistory:
    """Rows in the backlog window, plus the earliest hour ever stored.

    Hours before that first row are not misses. The table had not started yet.
    """

    first_window_end: datetime | None
    hours: list[StoredStructureHour]


def stored_hours_from_rows(rows: list[tuple[Any, Any, Any]]) -> list[StoredStructureHour]:
    out: list[StoredStructureHour] = []
    for window_end, counts, notes in rows:
        if not isinstance(window_end, datetime):
            continue
        note_list: list[str]
        if isinstance(notes, str):
            note_list = [notes]
        elif isinstance(notes, (list, tuple)):
            note_list = [str(note) for note in notes]
        else:
            note_list = []
        out.append(StoredStructureHour(
            window_end=hour_floor(window_end),
            source_row_counts=counts if isinstance(counts, dict) else {},
            notes=tuple(note_list),
        ))
    return out


def list_stored_structure_hours(uri: str, *, now: datetime) -> StructureHistory:
    """Hours already stored in the backlog window, and the earliest hour ever stored.

    The current hour is excluded from the window. It belongs to the live cycle.
    """
    import psycopg2

    moment = hour_floor(now)
    start = moment - timedelta(hours=BACKLOG_HOURS)
    conn = psycopg2.connect(uri)
    try:
        cur = conn.cursor()
        cur.execute("SET statement_timeout = 15000")
        cur.execute("SELECT min(window_end) FROM whole_body_structure_hourly")
        first = cur.fetchone()[0]
        cur.execute(
            "SELECT window_end, source_row_counts, notes "
            "FROM whole_body_structure_hourly "
            "WHERE window_end >= %s AND window_end < %s",
            (start, moment),
        )
        rows = cur.fetchall()
    finally:
        conn.close()
    first_end = hour_floor(first) if isinstance(first, datetime) else None
    return StructureHistory(first_window_end=first_end, hours=stored_hours_from_rows(rows))


def next_backlog_hour(
    stored: list[StoredStructureHour],
    *,
    now: datetime,
    skip: set[datetime] | None = None,
    first_window_end: datetime | None = None,
) -> datetime | None:
    """Oldest missing hour in the last 48 closed hours, else the oldest degraded one.

    ``skip`` holds hours this process already tried and could not publish. The current
    hour is the live cycle's job, so it is not a candidate. Hours before the first row
    the table ever stored are not candidates either: the producer had not started.
    """
    if first_window_end is None:
        if not stored:
            return None
        first_window_end = min(row.window_end for row in stored)
    blocked = {hour_floor(item) for item in (skip or set())}
    moment = hour_floor(now)
    start = max(moment - timedelta(hours=BACKLOG_HOURS), hour_floor(first_window_end))
    expected: list[datetime] = []
    hour = start
    while hour < moment:
        expected.append(hour)
        hour += timedelta(hours=1)
    have = {hour_floor(row.window_end): row for row in stored}
    for hour in expected:
        if hour not in have and hour not in blocked:
            return hour
    for hour in expected:
        row = have.get(hour)
        if row is None or hour in blocked:
            continue
        if structure_row_degraded(row.source_row_counts, row.notes):
            return hour
    return None


def window_closed(raw: np.ndarray, names: list[str], idx: np.ndarray, window_end: datetime) -> bool:
    """True when both sources of the two features have their last 5-minute bucket before
    window_end stored: the bus mirror rollup and the biometrics body pressures.

    Rows are insert-only, so an hour scored on a half-written window would stay wrong. The worker
    waits and retries while this is False (Orion's review of PR #4846). `.any()` per source is
    exact: one rollup row fills every bus column of a bucket (a partial or missing row leaves all
    of them NaN), and the body columns come from one summary row. Count channels (turns, acts) are
    zero-filled, so a missing row there cannot be told from a quiet bucket."""
    last = bucket_index(window_end) - 1
    hit = np.flatnonzero(idx == last)
    if not hit.size:
        return False
    for prefix in ("bus:", BODY_CHANNEL_PREFIX):
        cols = [j for j, n in enumerate(names) if n.startswith(prefix)]
        if not cols or not np.isfinite(raw[hit[0], cols]).any():
            return False
    return True


def window_missing_buckets(
    raw: np.ndarray, names: list[str], idx: np.ndarray, window_end: datetime, window: int
) -> dict[str, int]:
    """How many of the window's buckets have no bus row / no body row, so a degraded hour can be
    filtered in SQL, not only read in a note."""
    b_end = bucket_index(window_end)
    rows = (idx >= b_end - window) & (idx < b_end)
    out: dict[str, int] = {}
    for prefix, key in (("bus:", "meta:window_bus_buckets_missing"), (BODY_CHANNEL_PREFIX, "meta:window_body_buckets_missing")):
        cols = [j for j, n in enumerate(names) if n.startswith(prefix)]
        present = int(np.isfinite(raw[rows][:, cols]).any(axis=1).sum()) if cols and rows.any() else 0
        out[key] = window - present
    return out


def _hours_until_present(present: np.ndarray, window: int) -> int:
    """Hours from now until ``present`` passes the 90% and 75% rules, with no more holes. 0: it passes now."""
    span, per_hour = len(present), 12  # 5-minute buckets
    ahead = np.concatenate([present, np.ones(span + per_hour, dtype=bool)])
    for hours in range(span // per_hour + 2):
        rows = ahead[hours * per_hour:hours * per_hour + span]
        if rows.mean() >= MIN_PRESENCE and rows[-window:].mean() >= WINDOW_MIN_PRESENCE:
            break
    return hours


def bus_return_note(raw_span: np.ndarray, names: list[str], window: int, window_end: datetime) -> str | None:
    """When body_mind_coupling can be scored again, if holes in the bus record are what stops it.

    Worked out from the stored rows each hour, so the date moves when more buckets go bad. None when
    the bus was heard often enough: then something else is missing, and the other note says what."""
    sides = {}
    for side, prefix in (("bus", "bus:"), ("body", BODY_CHANNEL_PREFIX)):
        cols = [j for j, n in enumerate(names) if n.startswith(prefix)]
        sides[side] = np.isfinite(raw_span[:, cols]).any(axis=1)
    if len(raw_span) < window or not sides["bus"].any():
        return None
    wait = {side: _hours_until_present(present, window) for side, present in sides.items()}
    if not wait["bus"]:
        return None
    first = (window_end + timedelta(hours=max(wait.values()))).astimezone(timezone.utc)
    bus = sides["bus"]
    return (
        f"body_mind_coupling is empty because {'the bus and body records have' if wait['body'] else 'the bus record has'} holes, "
        f"not because body and mind came apart. Bus heard in full: {bus.mean():.1%} of the last {len(bus) // BUCKETS_PER_DAY} days "
        f"(needs {MIN_PRESENCE:.0%}), {bus[-window:].mean():.1%} of the last 24 h (needs {WINDOW_MIN_PRESENCE:.0%}). "
        f"Earliest window_end with a number: {first:%Y-%m-%d %H:%M}Z. New holes can move it later"
    )


def _pairs(reading: live.FeatureReading, links: ChannelLinks | None) -> list[StructurePairV1] | None:
    if reading.top_pairs is None:
        return None
    return [
        StructurePairV1(
            body=p.body,
            mind=p.mind,
            r=round(p.r, 4),
            link=LINK_UNKNOWN if links is None else links.classify(p.body_members, p.mind_members),  # type: ignore[arg-type]
            wildcard=p.wildcard,
        )
        for p in reading.top_pairs
    ]


def _feature(
    reading: live.FeatureReading, verdict: str, links: ChannelLinks | None = None
) -> StructureFeatureV1:
    z, p = reading.z_and_p_real()
    return StructureFeatureV1(
        observed=round(reading.observed, 6),
        null_mean=round(reading.null_mean, 6),
        null_sd=round(reading.null_sd, 6),
        z=None if z is None else round(z, 4),
        p_real=p,
        n_null=len(reading.null),
        null_min_gap_buckets=reading.null_min_gap,
        channels=reading.channels,
        channels_by_group=reading.channels_by_group,
        gate_verdict=verdict,  # type: ignore[arg-type]
        channel_set_hash=reading.channel_set_hash,
        top_pairs=_pairs(reading, links),
    )


def build_structure(
    raw: np.ndarray,
    names: list[str],
    group: dict[str, str],
    idx: np.ndarray,
    *,
    window_end: datetime,
    source_row_counts: dict[str, int],
    generated_at: datetime | None = None,
    span_days: int = live.SPAN_DAYS,
    n_null: int = live.N_NULL,
    seed: int = STRUCTURE_SEED,
    links: ChannelLinks | None = None,
) -> WholeBodyStructureV1:
    """Pure: loaded levels -> one WholeBodyStructureV1 for the 24 h ending at ``window_end``.

    Without ``links`` the named pairs are still published, each marked ``unknown``."""
    window = live.WINDOW_BUCKETS
    b_end = bucket_index(window_end)  # exclusive: the bucket that starts at window_end
    window_start = window_end - timedelta(minutes=5 * window)
    span_start = window_end - timedelta(days=span_days)
    notes: list[str] = []
    body = body_mind = None
    if raw.size and names:
        res = wbs.tod_residuals(raw, idx)
        rng = np.random.default_rng(seed + b_end)
        # Body block: every row with any body surprise up to the window end (replay _body_block).
        before = idx < b_end
        body_cols = [j for j, n in enumerate(names) if n.startswith(BODY_CHANNEL_PREFIX)]
        has_body = before & (np.isfinite(res[:, body_cols]).any(axis=1) if body_cols else False)
        rows = np.flatnonzero(has_body)
        res_body = res[rows.min():int(np.flatnonzero(before).max()) + 1] if rows.size else res[:0]
        if len(res_body) < window:
            notes.append(f"body_coupling: {len(res_body)} rows of body surprise, needs at least {window}")
        else:
            r_body, why = live.body_coupling(res_body, names, window=window, n_null=n_null, rng=rng)
            if r_body is not None:
                body = _feature(r_body, "keep")
            elif why:
                notes.append(why)
        # Whole-body block: the last span_days (the replay's whole-body block had ~8 days).
        mask = (idx >= bucket_index(span_start)) & before
        raw_span, res_span = raw[mask], res[mask]
        if len(res_span) < window:
            notes.append(f"body_mind_coupling: span has {len(res_span)} rows, needs at least {window}")
        else:
            r_bm, why = live.body_mind_coupling(
                raw_span, res_span, names, group, window=window, n_null=n_null, rng=rng
            )
            if r_bm is not None:
                body_mind = _feature(r_bm, "keep_provisional_display_only", links)
                notes.append(LEFT_OUT_NOTE)
            elif why:
                notes.append(why)
                back = bus_return_note(raw_span, names, window, window_end)
                if back:
                    notes.append(back)
    else:
        notes.append("loader returned no channels")
    return WholeBodyStructureV1(
        structure_id=f"wbs:{window_end.astimezone(timezone.utc).isoformat()}",
        generated_at=generated_at or datetime.now(timezone.utc),
        window_start=window_start,
        window_end=window_end,
        span_start=span_start,
        insufficient_data=body is None and body_mind is None,
        body_coupling=body,
        body_mind_coupling=body_mind,
        source_row_counts=dict(source_row_counts),
        notes=notes,
    )


def run_structure_cycle(
    *,
    postgres_uri: str,
    bus_url: str,
    bus_enabled: bool = True,
    service_name: str = "orion-field-digester",
    service_version: str = "0.1.0",
    node_name: str = "athena",
    biometrics_node: str = DEFAULT_BIOMETRICS_NODE,
    now: datetime | None = None,
    require_closed: bool = True,
    publish_degraded: bool = True,
) -> Dict[str, Any]:
    """Load, compute, publish. Never raises; returns a summary for the worker to log.

    With require_closed, an hour whose last bus bucket is not stored yet is not published
    (stage "window_incomplete"); the worker retries. Without it, the row is published with a note.
    With publish_degraded false, a row that is still degraded is not published (stage
    "still_degraded"), so a backlog pass does not overwrite a bad hour with another bad hour."""
    started = time.monotonic()
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    window_end = moment.replace(minute=0, second=0, microsecond=0)
    since = window_end - timedelta(days=LOAD_DAYS)
    try:
        raw, names, group, idx, counts = load(
            postgres_uri, since, until=window_end, biometrics_node=biometrics_node
        )
        closed = window_closed(raw, names, idx, window_end)
        if not closed and require_closed:
            return {"ok": False, "stage": "window_incomplete", "error": "last bus bucket not stored yet",
                    "structure_id": None, "published": False,
                    "elapsed_seconds": round(time.monotonic() - started, 3)}
        missing = window_missing_buckets(raw, names, idx, window_end, live.WINDOW_BUCKETS)
        links, link_error = None, None
        try:
            links = load_links_twice(
                postgres_uri, window_end - timedelta(minutes=5 * live.WINDOW_BUCKETS), window_end,
                budget_sec=LINK_BUDGET_SEC,
            )
        except Exception as exc:  # the row is still worth storing; its pairs say "unknown"
            logger.warning("whole_body_structure_link_read_failed: %s", exc)
            link_error = type(exc).__name__
        row = build_structure(raw, names, group, idx, window_end=window_end,
                              source_row_counts={**counts, **missing}, links=links)
        if link_error:
            row.notes.append(f"body_mind_coupling: could not read message links ({link_error}); pair links unknown")
        if not closed:
            row.notes.append(
                "window's last bucket was never stored (bus or body); scored on what was there: "
                f"{missing['meta:window_bus_buckets_missing']} bus and "
                f"{missing['meta:window_body_buckets_missing']} body buckets of {live.WINDOW_BUCKETS} missing"
            )
        if structure_row_degraded(row.source_row_counts, row.notes):
            row.source_row_counts[STRUCTURE_PUBLISHED_DEGRADED_KEY] = 1
    except Exception as exc:
        logger.warning("whole_body_structure_cycle_failed: %s", exc, exc_info=True)
        return {"ok": False, "stage": "measurement", "error": str(exc), "structure_id": None,
                "published": False, "elapsed_seconds": round(time.monotonic() - started, 3)}
    if not publish_degraded and structure_row_degraded(row.source_row_counts, row.notes):
        return {"ok": False, "stage": "still_degraded", "error": "hour still degraded; left the stored row",
                "structure_id": row.structure_id, "published": False,
                "elapsed_seconds": round(time.monotonic() - started, 3)}
    result = publish_structure(
        bus_url=bus_url,
        bus_enabled=bus_enabled,
        structure=row,
        service_name=service_name,
        service_version=service_version,
        node_name=node_name,
    )
    return {
        "ok": bool(result.get("ok")),
        "stage": "completed" if result.get("ok") else "publish",
        "error": result.get("error"),
        "structure_id": row.structure_id,
        "insufficient_data": row.insufficient_data,
        "body_coupling_z": row.body_coupling.z if row.body_coupling else None,
        "body_mind_coupling_z": row.body_mind_coupling.z if row.body_mind_coupling else None,
        "published": bool(result.get("ok")),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
