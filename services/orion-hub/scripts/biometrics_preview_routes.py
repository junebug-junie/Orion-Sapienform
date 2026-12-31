"""Hub read API backing the Cognitive EKG card's Biometrics toggle + deep-inspection modal.

Athena, circe and hecate are the live host nodes; a third node (`atlas`) was
decommissioned 2026-08-20 and is rejected explicitly rather than silently
dropped or forwarded as a doomed cross-host call (see `biometrics_node_client.py`).

Postgres access follows `cabinet_sensors_routes.py`'s convention (async
`asyncpg` against `DATABASE_URL`, `timestamp::timestamptz` cast because that
column is `text`, not native timestamp) for `/history`, since it is reading
the same `orion_biometrics_summary` table that file already queries -- through
a bounded module-level pool (`_pg_pool`), not a connection per request. `/induction`
is the one route that needs a sync SQLAlchemy `Engine` because it calls the
existing `orion.substrate.metacog_trend_signals.latest_biometrics_induction_by_node`
helper directly rather than re-deriving that query. That helper is blocking, so
the route runs it in a worker thread rather than on the event loop -- see
`_induction_engine`/`api_biometrics_preview_induction` for the incident that
forced this.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Sequence

from fastapi import APIRouter, HTTPException, Query

from orion.substrate.metacog_trend_signals import latest_biometrics_induction_by_node

from . import biometrics_node_client, gpu_pool_routes
from .biometrics_node_client import BiometricsNodeClientError, LIVE_NODES
from .cabinet_ambient_routes import _parse_db_timestamp, downsample_points, parse_window
from .rest_mode_routes import hosts_at_rest
from .settings import settings

logger = logging.getLogger("orion-hub.biometrics-preview")

router = APIRouter(prefix="/api/biometrics/preview", tags=["biometrics-preview"])

DECOMMISSIONED_NODES: tuple[str, ...] = ("atlas",)

#: channel name -> which JSONB column on orion_biometrics_summary it lives in.
#: Pressure channel names per orion/telemetry/biometrics_pipeline.py's
#: PRESSURE channel set; composite names per the same module's `composites`
#: dict ("strain", "homeostasis", "stability").
_CHANNEL_COLUMN: dict[str, str] = {
    "strain": "composites",
    "homeostasis": "composites",
    "stability": "composites",
    "cpu": "pressures",
    "gpu_util": "pressures",
    "gpu_mem": "pressures",
    "mem": "pressures",
    "swap": "pressures",
    "disk": "pressures",
    "net": "pressures",
    "thermal": "pressures",
    "power": "pressures",
    "disk_capacity": "pressures",
    "fan": "pressures",
    # Raw watts, not a 0-1 pressure -- lives in the `measurements` JSONB column, not
    # `pressures`. Only athena writes this into its own summary row today (self-reported
    # via iLO); circe's current reading comes from the live cluster read in /snapshot
    # above (cluster_measurements_by_node), not from history, since circe's own PDU proxy
    # value is computed on athena and never persisted into circe's own summary row.
    "chassis_watts": "measurements",
    # Raw degrees C: hottest motherboard chipset/voltage-regulator sensor, read from each
    # node's own BMC and written into its own summary row (see extract_measurements).
    "board_temp_c_max": "measurements",
}

# Injectable seam for tests, same pattern as cabinet_sensors_routes._history_query.
HistoryQuery = Callable[..., Awaitable[Sequence[Mapping[str, Any]]]]
_history_query: HistoryQuery | None = None

InductionEngineFactory = Callable[[], Any]
_induction_engine_factory: InductionEngineFactory | None = None


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(value: Any) -> str:
    from .cabinet_ambient_routes import _parse_db_timestamp

    return _parse_db_timestamp(value).isoformat().replace("+00:00", "Z")


def _validate_node(node: str) -> str:
    """Lowercase/validate a node name. Raises 404 for unknown/decommissioned nodes.

    A decommissioned node gets a distinguishable reason from a plain typo/unknown
    node -- "no longer exists" is a different fact than "never existed" -- same
    absent-is-not-a-guess discipline this codebase applies to readings.
    """
    normalized = (node or "").strip().lower()
    if normalized in LIVE_NODES:
        return normalized
    if normalized in DECOMMISSIONED_NODES:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "node_decommissioned",
                "node": normalized,
                "live_nodes": list(LIVE_NODES),
            },
        )
    raise HTTPException(
        status_code=404,
        detail={
            "error": "unknown_node",
            "node": normalized,
            "live_nodes": list(LIVE_NODES),
        },
    )


#: A pool state older than this is not used for labels (the pool publishes every ~5 s).
POOL_STATE_MAX_AGE_SEC = 60.0
#: Discovery statuses that mean the role is not on its card right now.
_NOT_RESIDENT = {"evicted", "unloaded"}
#: Discovery statuses that mean the role is up and answering.
_HEALTHY = {"confirmed", "static"}
LANE_UNASSIGNED = "unassigned"
LANE_NO_POOL_STATE = "no pool state"


def lane_map_from_pool_state(
    node: str, state: Any, now: Optional[datetime] = None
) -> tuple[Dict[str, str], str]:
    """GPU index -> the roles on that card right now, from one ``GpuPoolStateV1`` payload (dict).

    Returns ``(labels, default)``: ``default`` is the label for an index the map lacks. Stage 5.5 of
    docs/superpowers/specs/2026-09-29-gpu-pool-stage5-world-diffusion-generic-actuation.md (Decision 4)
    -- this replaced the hand-maintained ``GPU_LANE_MAP_{ATHENA,CIRCE}_JSON`` keys, which were ``{}`` in
    production, so every card read "unassigned".

    - A node the pool does not manage (athena: no pool, a non-goal) -> ``({}, "unassigned")``.
    - Multi-host pool: only cards whose ``host`` (else the state's ``host``) is ``node`` are labelled;
      ``index`` repeats across nodes (circe gpu0 and hecate's card are both 0).
    - No pool state, a state without ``host`` (a pre-5.5 pool) or one older than
      ``POOL_STATE_MAX_AGE_SEC`` -> ``({}, "no pool state")``: unknown, which is not the same fact as
      "nothing assigned".
    - A role is on a card when its discovery status is not ``evicted``/``unloaded`` (so the loaded
      side of a swap card, e.g. ``agent-gpu2`` or ``diffusion``). A resident role that is not healthy
      (``down``/``mismatch``/``silent``) keeps its name with the status in brackets. Services report
      ``static`` when healthy, never ``confirmed``.
    - A card with no ``index`` in the pool YAML is not labelled (it is never guessed).
    """
    if not isinstance(state, dict):
        return {}, LANE_NO_POOL_STATE
    host = state.get("host")
    if not isinstance(host, str) or not host:
        # A pre-5.5 pool sends neither host nor card index: labels cannot be joined yet.
        return {}, LANE_NO_POOL_STATE
    host = host.strip().lower()

    def card_node(card: dict) -> str:
        # Multi-host pool: each card names its node; a pre-multi-host pool's cards are all on ``host``.
        return str(card.get("host") or host).strip().lower()

    if not any(isinstance(c, dict) and card_node(c) == node for c in state.get("cards") or []):
        return {}, LANE_UNASSIGNED
    generated = state.get("generated_at")
    try:
        at = datetime.fromisoformat(str(generated).replace("Z", "+00:00"))
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return {}, LANE_NO_POOL_STATE
    # generated_at is the pool service's clock (it runs on athena, like Hub; `host` is the node whose
    # cards it manages). 60 s against a 5 s publish cadence also tolerates skew if they ever split.
    if ((now or _now_utc()) - at).total_seconds() > POOL_STATE_MAX_AGE_SEC:
        return {}, LANE_NO_POOL_STATE

    on_card: dict[str, list[str]] = {}
    for role in state.get("roles") or []:
        if not isinstance(role, dict) or role.get("status") in _NOT_RESIDENT:
            continue
        name = str(role.get("role") or "")
        if not name:
            continue
        status = role.get("status")
        label = name if status in _HEALTHY else f"{name} [{status or 'unknown'}]"
        for card in role.get("cards") or []:
            on_card.setdefault(str(card), []).append(label)

    labels: Dict[str, str] = {}
    for card in state.get("cards") or []:
        if not isinstance(card, dict) or card.get("index") is None or card_node(card) != node:
            continue
        roles = on_card.get(str(card.get("card")), [])
        label = ", ".join(roles) if roles else "nothing loaded"
        if card.get("lent"):
            label += " (lent)"
        swap_state = card.get("swap_state")
        if swap_state and swap_state != "idle":
            seat = card.get("swap_role")
            label += f" [{swap_state}{' ' + str(seat) if seat else ''}]"
        labels[str(card["index"])] = label
    return labels, LANE_UNASSIGNED


def pool_lane_map(node: str, now: Optional[datetime] = None) -> tuple[Dict[str, str], str]:
    """``lane_map_from_pool_state`` over Hub's live pool feed (``orion:gpu_pool:state``)."""
    return lane_map_from_pool_state(node, gpu_pool_routes.feed.snapshot().get("state"), now=now)


async def _why_silent(node: str) -> Dict[str, Any]:
    """A node Juniper powered down on purpose is resting, not unreachable (rest_mode_routes.py)."""
    if node in await hosts_at_rest():
        return {"error": "node_resting", "status": "RESTING"}
    return {"error": "node_unreachable"}


@router.get("/snapshot")
async def api_biometrics_preview_snapshot(node: str = Query(...)) -> Dict[str, Any]:
    nid = _validate_node(node)
    try:
        payload = await biometrics_node_client.fetch_snapshot(nid)
    except BiometricsNodeClientError as exc:
        logger.warning("biometrics preview snapshot unavailable for %s: %s", nid, exc)
        return {"ok": False, "node": nid, **await _why_silent(nid)}
    node_payload = (payload.get("nodes") or {}).get(nid, {}) if isinstance(payload, dict) else {}
    cluster_payload = payload.get("cluster") if isinstance(payload, dict) else None
    return {
        "ok": True,
        "node": nid,
        "as_of": node_payload.get("as_of"),
        "freshness_s": node_payload.get("freshness_s"),
        "status": node_payload.get("status"),
        "reason": node_payload.get("reason"),
        "summary": node_payload.get("summary") or {},
        "induction": node_payload.get("induction") or {},
        # Per-node raw measurements (e.g. chassis_watts) this node's own biometrics hub
        # aggregator computed, keyed by node -- see BiometricsClusterV1.measurements_by_node.
        # Only the node whose PDU-proxy poller is configured (athena, for circe's wattage)
        # will actually have a proxied entry for another node; absent means unmeasured, not
        # zero, same as every other measurement in this module.
        "cluster_measurements_by_node": (cluster_payload or {}).get("measurements_by_node") if isinstance(cluster_payload, dict) else None,
    }


#: Bounded, lazily-created asyncpg pool shared by every read in this module.
#: Both history routes previously did `asyncpg.connect()` per request and
#: closed it again -- a full TCP + auth round trip on a polled path, and
#: unbounded concurrency against a Postgres instance with live
#: connection-exhaustion history (PR #2010). A small pool caps this module's
#: footprint at POOL_MAX_SIZE connections no matter how many operators have
#: the modal open.
_PG_POOL: Any = None
_PG_POOL_DSN: str = ""
#: The event loop `_PG_POOL` was created on. An asyncpg pool holds
#: loop-bound futures, so reusing one from a different loop fails at runtime
#: with "got Future ... attached to a different loop" -- caught by the
#: real-Postgres tests, each of which runs its own loop. Production has a
#: single long-lived loop and never trips this, but a module-global pool with
#: no loop identity is a latent trap, not a test-only inconvenience.
_PG_POOL_LOOP: Any = None
_PG_POOL_LOCK: asyncio.Lock | None = None
#: Guards the loop-identity swap across THREADS (see _pg_pool). An
#: asyncio.Lock cannot, which is the whole point.
_PG_POOL_SWAP_LOCK = threading.Lock()
POOL_MIN_SIZE = 1
POOL_MAX_SIZE = 4
#: Every wait on this pool is bounded. Without these an unreachable-but-not-
#: refusing Postgres, or one slow query, turns a polled route into an
#: indefinite hang with no error and no 500 -- the browser just spins. The old
#: connection-per-request code could not do that; a pool can.
POOL_CONNECT_TIMEOUT_SEC = 2.0
POOL_COMMAND_TIMEOUT_SEC = 10.0
POOL_ACQUIRE_TIMEOUT_SEC = 5.0


async def _pg_pool():
    """Lazily create (and reuse) this module's connection pool.

    Created on first use rather than in `main.py`'s lifespan so the routes
    stay self-contained and a hub booted without DATABASE_URL still starts;
    the lock keeps a burst of concurrent first-requests from each building
    their own pool.
    """
    global _PG_POOL, _PG_POOL_DSN, _PG_POOL_LOOP, _PG_POOL_LOCK
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured")

    import asyncpg

    loop = asyncio.get_running_loop()
    # The loop-identity swap runs under a *threading* lock, not the asyncio
    # one. An asyncio.Lock gives no cross-thread mutual exclusion, and two
    # event loops on two threads is precisely the situation this branch
    # exists for -- guarding it with the asyncio lock would be guarding the
    # race with the thing the race is about. (Live in this repo's own tests:
    # a Starlette TestClient portal thread alongside an asyncio.run in the
    # main thread.)
    with _PG_POOL_SWAP_LOCK:
        if _PG_POOL_LOOP is not None and _PG_POOL_LOOP is not loop:
            stale = _PG_POOL
            _PG_POOL, _PG_POOL_LOOP, _PG_POOL_LOCK = None, None, None
            if stale is not None:
                # close() would have to be awaited on the pool's own (foreign,
                # possibly dead) loop. terminate() is synchronous and closes
                # the transports outright, so the backends are actually
                # released instead of leaked -- POOL_MIN_SIZE eagerly opens a
                # connection, so every abandonment would otherwise strand at
                # least one live Postgres backend, and this repo has real
                # connection-exhaustion history (PR #2010).
                try:
                    stale.terminate()
                except Exception:  # noqa: BLE001 -- best effort by definition
                    logger.warning("biometrics preview pool terminate failed on loop change")
                logger.warning(
                    "biometrics preview pool discarded: created on a different event loop"
                )
        if _PG_POOL_LOCK is None:
            _PG_POOL_LOCK = asyncio.Lock()
        lock = _PG_POOL_LOCK

    async with lock:
        if _PG_POOL is not None and _PG_POOL_DSN != database_url:
            stale, _PG_POOL = _PG_POOL, None
            try:
                await stale.close()
            except Exception:  # noqa: BLE001 -- replacing it either way
                logger.warning("biometrics preview pool close failed on DSN change")
        if _PG_POOL is None:
            pool = await asyncpg.create_pool(
                dsn=database_url,
                min_size=POOL_MIN_SIZE,
                max_size=POOL_MAX_SIZE,
                # Bound the two waits asyncpg would otherwise leave unbounded:
                # a black-holed (not refused) Postgres blocks TCP connect for
                # the OS default ~130s, and a query with no command_timeout
                # can hold a pooled connection indefinitely.
                timeout=POOL_CONNECT_TIMEOUT_SEC,
                command_timeout=POOL_COMMAND_TIMEOUT_SEC,
            )
            _PG_POOL, _PG_POOL_DSN, _PG_POOL_LOOP = pool, database_url, loop
        # Read under the lock: returning the global afterwards could hand back
        # a pool a concurrent swap had already replaced, or None.
        return _PG_POOL


async def aclose() -> None:
    """Release this module's Postgres resources on hub shutdown.

    Called from main.py's shutdown handler alongside memory_pg_pool, so the
    module's pool and engine are not simply left to process exit. Best effort:
    shutdown must not fail because a teardown did.
    """
    global _PG_POOL, _PG_POOL_DSN, _PG_POOL_LOOP, _INDUCTION_ENGINE, _INDUCTION_ENGINE_URI
    pool, _PG_POOL, _PG_POOL_DSN, _PG_POOL_LOOP = _PG_POOL, None, "", None
    if pool is not None:
        try:
            await pool.close()
            logger.info("biometrics_preview_pool_closed")
        except Exception as exc:  # noqa: BLE001 -- teardown is best effort
            logger.warning("biometrics_preview_pool_close_error error=%s", exc)
    engine, _INDUCTION_ENGINE, _INDUCTION_ENGINE_URI = _INDUCTION_ENGINE, None, ""
    if engine is not None:
        try:
            engine.dispose()
            logger.info("biometrics_induction_engine_disposed")
        except Exception as exc:  # noqa: BLE001 -- teardown is best effort
            logger.warning("biometrics_induction_engine_dispose_error error=%s", exc)


async def query_channel_history_rows(
    *, node: str, channel: str, column: str, hours: int
) -> Sequence[Mapping[str, Any]]:
    """No `::timestamptz` cast on the bound cutoff parameter (confirmed live
    2026-09-02): asyncpg infers a `$n::timestamptz` cast as "this parameter
    must already be a datetime.datetime", and errors on a plain string.
    This table's `timestamp` column is TEXT (see BiometricsSummarySQL). Bind
    ``biometrics_summary_cutoff()`` — sql-writer's ``YYYY-MM-DD HH:MM:SS+00``
    form — not ISO-Z; space vs ``T`` made default 24h windows empty
    (2026-09-13).
    """
    from .cabinet_ambient_routes import biometrics_summary_cutoff

    cutoff = biometrics_summary_cutoff(_now_utc() - timedelta(hours=hours))
    pool = await _pg_pool()
    async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_SEC) as connection:
        return await connection.fetch(
            f"""
            SELECT
              timestamp AS t,
              ({column}->>$3)::double precision AS v
            FROM orion_biometrics_summary
            WHERE node = $1
              AND timestamp >= $2
              AND {column} ? $3
            ORDER BY timestamp ASC
            """,
            node,
            cutoff,
            channel,
        )


@router.get("/history")
async def api_biometrics_preview_history(
    node: str = Query(...),
    channel: str = Query(...),
    window: str = Query("24h"),
) -> Dict[str, Any]:
    nid = _validate_node(node)
    column = _CHANNEL_COLUMN.get(channel)
    if column is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "unknown_channel", "channel": channel, "known_channels": sorted(_CHANNEL_COLUMN)},
        )
    try:
        hours = parse_window(window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    max_points = int(settings.CABINET_AMBIENT_HISTORY_MAX_POINTS)
    base = {"node": nid, "channel": channel, "window": window}
    query = _history_query or query_channel_history_rows
    try:
        rows = await query(node=nid, channel=channel, column=column, hours=hours)
        points = [
            {"t": _iso_utc(row["t"]), "v": float(row["v"])}
            for row in rows
            if row.get("t") is not None and row.get("v") is not None
        ]
        # downsample_points bucket-averages a fixed field set (rms/peak/activity);
        # wrap/unwrap through "rms" the same way cabinet_sensors_routes does for
        # its own single-value series, rather than duplicating bucket logic.
        wrapped = [{"t": p["t"], "rms": p["v"]} for p in points]
        sampled = downsample_points(wrapped, max_points)
        series = [{"t": p["t"], "v": p["rms"]} for p in sampled if p.get("rms") is not None]
    except Exception as exc:
        logger.warning("Biometrics preview history unavailable for %s/%s: %s", nid, channel, exc)
        return {"ok": False, **base, "series": [], "error": "history_unavailable"}

    return {"ok": True, **base, "series": series, "n_raw": len(points)}


async def query_multi_channel_history_rows(
    *, node: str, columns_by_channel: dict[str, str], hours: int
) -> Sequence[Mapping[str, Any]]:
    """One connection, one query, N channels -- the multi-channel sibling of
    query_channel_history_rows. Added because the modal's Trended section
    originally called /history once per channel (up to 14 concurrent
    connections per node-detail open); this repo has live incident history
    with Postgres connection exhaustion (PR #2010), so N connections opening
    at once -- exactly when an operator is trying to diagnose a problem -- is
    a real risk, not a theoretical one. Both this and the single-channel
    sibling now go through `_pg_pool()`, which caps the whole module at
    POOL_MAX_SIZE connections regardless of caller count.

    Same no-`::timestamptz`-cast-on-the-bound-parameter fix as
    query_channel_history_rows above -- see that function's docstring.
    """
    from .cabinet_ambient_routes import biometrics_summary_cutoff

    cutoff = biometrics_summary_cutoff(_now_utc() - timedelta(hours=hours))
    # Channel names are validated against the fixed _CHANNEL_COLUMN whitelist
    # before reaching here (never raw user input as a SQL identifier);
    # aliased positionally (c0, c1, ...) rather than by channel name so the
    # channel string itself never has to be interpolated as an identifier.
    aliases = list(columns_by_channel.items())
    select_cols = ",\n              ".join(
        f"({column}->>'{channel}')::double precision AS c{i}"
        for i, (channel, column) in enumerate(aliases)
    )
    pool = await _pg_pool()
    async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_SEC) as connection:
        rows = await connection.fetch(
            f"""
            SELECT
              timestamp AS t,
              {select_cols}
            FROM orion_biometrics_summary
            WHERE node = $1
              AND timestamp >= $2
            ORDER BY timestamp ASC
            """,
            node,
            cutoff,
        )
    # Translate positional c0..cN back to channel names for the caller.
    channel_by_alias = {f"c{i}": channel for i, (channel, _column) in enumerate(aliases)}
    return [
        {"t": row["t"], **{channel_by_alias[alias]: row[alias] for alias in channel_by_alias}}
        for row in rows
    ]


_history_multi_query: Callable[..., Awaitable[Sequence[Mapping[str, Any]]]] | None = None


@router.get("/history_multi")
async def api_biometrics_preview_history_multi(
    node: str = Query(...),
    channels: str = Query(...),
    window: str = Query("24h"),
) -> Dict[str, Any]:
    """Same data as N calls to /history, in one request/one Postgres
    connection -- see query_multi_channel_history_rows for why this exists.
    """
    nid = _validate_node(node)
    requested = [c.strip() for c in channels.split(",") if c.strip()]
    unknown = [c for c in requested if c not in _CHANNEL_COLUMN]
    if unknown or not requested:
        raise HTTPException(
            status_code=400,
            detail={"error": "unknown_channel", "channels": unknown or requested, "known_channels": sorted(_CHANNEL_COLUMN)},
        )
    try:
        hours = parse_window(window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    max_points = int(settings.CABINET_AMBIENT_HISTORY_MAX_POINTS)
    base = {"node": nid, "channels": requested, "window": window}
    columns_by_channel = {c: _CHANNEL_COLUMN[c] for c in requested}
    query = _history_multi_query or query_multi_channel_history_rows
    try:
        rows = await query(node=nid, columns_by_channel=columns_by_channel, hours=hours)
        series: dict[str, list[dict[str, Any]]] = {c: [] for c in requested}
        raw_counts: dict[str, int] = {c: 0 for c in requested}
        for channel in requested:
            points = [
                {"t": _iso_utc(row["t"]), "v": float(row[channel])}
                for row in rows
                if row.get("t") is not None and row.get(channel) is not None
            ]
            raw_counts[channel] = len(points)
            wrapped = [{"t": p["t"], "rms": p["v"]} for p in points]
            sampled = downsample_points(wrapped, max_points)
            series[channel] = [{"t": p["t"], "v": p["rms"]} for p in sampled if p.get("rms") is not None]
    except Exception as exc:
        logger.warning("Biometrics preview multi-history unavailable for %s/%s: %s", nid, requested, exc)
        return {"ok": False, **base, "series": {c: [] for c in requested}, "error": "history_unavailable"}

    return {"ok": True, **base, "series": series, "n_raw": raw_counts}


#: Process-wide SQLAlchemy engine for /induction, keyed by the URI it was built
#: for. Rebuilt only if POSTGRES_URI changes under us.
_INDUCTION_ENGINE: Any = None
_INDUCTION_ENGINE_URI: str = ""
INDUCTION_CONNECT_TIMEOUT_SEC = 2
#: Caps how much of the loop's *shared* default thread executor this one
#: polled route can occupy. `asyncio.to_thread` uses that shared executor
#: (min(32, cpu+4) workers), so an induction query that hangs past the
#: route's own timeout -- which abandons the thread, it does not cancel it --
#: would otherwise accumulate stuck workers and starve unrelated hub work.
#: That is the same class of failure this route was fixed for, just moved.
_INDUCTION_SLOTS = threading.Semaphore(4)


def _induction_engine():
    """Cached engine, NOT one per request.

    This route is polled (the Cognitive EKG card refreshes every
    CARD_POLL_MS, per node), so the previous `create_engine(...)` per call
    built a fresh connection pool and opened a fresh TCP connection on every
    poll -- pure overhead on a hot path, and needless pressure on a Postgres
    instance with live connection-exhaustion history (PR #2010).

    `statement_timeout` is set as a per-connection GUC via `connect_args`,
    matching `services/orion-cortex-exec/app/metacog_trend_reader.py::_get_engine`
    -- the other caller of this same helper. `latest_biometrics_induction_by_node`
    opens its own short-lived `engine.connect()`, so there is no single
    transaction to hang a `SET LOCAL` on.
    """
    global _INDUCTION_ENGINE, _INDUCTION_ENGINE_URI
    if _induction_engine_factory is not None:
        return _induction_engine_factory()
    from sqlalchemy import create_engine

    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        raise RuntimeError("POSTGRES_URI is not configured")
    if _INDUCTION_ENGINE is None or _INDUCTION_ENGINE_URI != uri:
        timeout_ms = int(settings.BIOMETRICS_INDUCTION_STATEMENT_TIMEOUT_MS)
        stale = _INDUCTION_ENGINE
        _INDUCTION_ENGINE = create_engine(
            uri,
            pool_pre_ping=True,
            connect_args={
                # statement_timeout bounds the query; connect_timeout bounds
                # getting to it. Without the latter, a black-holed (not
                # refused) Postgres blocks the worker thread in TCP connect
                # for the OS default ~130s -- long past the route's own
                # timeout, so the threads pile up invisibly at 10s polling.
                "connect_timeout": INDUCTION_CONNECT_TIMEOUT_SEC,
                "options": f"-c statement_timeout={timeout_ms}",
            },
        )
        _INDUCTION_ENGINE_URI = uri
        if stale is not None:
            # Mirror _pg_pool's DSN-change handling: drop the old QueuePool's
            # checked-in connections instead of leaving them to the GC.
            try:
                stale.dispose()
            except Exception:  # noqa: BLE001 -- replacing it either way
                logger.warning("biometrics induction engine dispose failed on URI change")
    return _INDUCTION_ENGINE


def _induction_sync(node: str) -> dict[str, Any]:
    """Blocking half of /induction. Runs in a worker thread, never inline."""
    if not _INDUCTION_SLOTS.acquire(blocking=False):
        raise RuntimeError("induction_busy: all induction worker slots in use")
    try:
        engine = _induction_engine()
        by_node = latest_biometrics_induction_by_node(engine, [node])
        return by_node.get(node, {})
    finally:
        _INDUCTION_SLOTS.release()


@router.get("/induction")
async def api_biometrics_preview_induction(node: str = Query(...)) -> Dict[str, Any]:
    """`latest_biometrics_induction_by_node` is a synchronous SQLAlchemy call.

    Calling it inline from this `async def` blocked the hub's whole event
    loop for the duration of the query -- confirmed live 2026-09-03: with the
    Biometrics card polling this route, a request for a *static JS file*
    stalled 47-60s, and four concurrent /induction calls pushed an unrelated
    endpoint from 8ms to 1.10s (four ~250ms queries serializing on the loop).
    That is the "tabs take 30 seconds to load" report. `asyncio.to_thread`
    keeps the loop free; `wait_for` bounds the route even when the thread is
    stuck before the query starts (pool checkout, TCP connect), which
    statement_timeout alone cannot cover.

    Fail-open by contract: any timeout or error renders as
    `ok: false, metrics: {}` -- an honestly-absent reading, never a
    zero-filled placeholder and never a 500.

    The two error values discriminate, because statement_timeout (2000ms)
    fires before this wait_for (3.0s): a slow QUERY is cancelled by Postgres
    and surfaces as `induction_unavailable`, so `induction_timeout` in the
    logs specifically means the worker never got as far as running the query
    -- TCP connect, pool checkout, or a saturated default thread executor.
    """
    nid = _validate_node(node)
    timeout_sec = float(settings.BIOMETRICS_INDUCTION_FETCH_TIMEOUT_SEC)
    t0 = time.perf_counter()
    try:
        metrics = await asyncio.wait_for(
            asyncio.to_thread(_induction_sync, nid), timeout=timeout_sec
        )
    except asyncio.TimeoutError:
        logger.warning(
            "biometrics_induction_timeout node=%s elapsed_ms=%s timeout_sec=%s",
            nid,
            int((time.perf_counter() - t0) * 1000),
            timeout_sec,
        )
        return {"ok": False, "node": nid, "metrics": {}, "error": "induction_timeout"}
    except Exception as exc:
        logger.warning("Biometrics preview induction unavailable for %s: %s", nid, exc)
        return {"ok": False, "node": nid, "metrics": {}, "error": "induction_unavailable"}
    return {"ok": bool(metrics), "node": nid, "metrics": metrics}


@router.get("/gpu")
async def api_biometrics_preview_gpu(node: str = Query(...), limit: int = Query(40, ge=1, le=100)) -> Dict[str, Any]:
    """Each node keeps 120 raw samples (one per 30 s) and its own API returns at most 100, so
    ``limit=100`` is about the last 50 minutes."""
    nid = _validate_node(node)
    try:
        payload = await biometrics_node_client.fetch_raw_recent(nid, limit=limit)
    except BiometricsNodeClientError as exc:
        logger.warning("biometrics preview gpu unavailable for %s: %s", nid, exc)
        return {"ok": False, "node": nid, "gpus": [], **await _why_silent(nid)}

    lane_map, lane_default = pool_lane_map(nid)
    cards = gpu_cards_from_raw_recent(payload, lane_map, lane_default)
    return {"ok": bool(cards), "node": nid, "gpus": cards}


def _gpu_num(value: Any) -> Optional[float]:
    """nvidia-smi text (``" 44"``, ``"[N/A]"``) as a float. None when it is absent, not a number
    or negative: a missing reading is never zero."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def gpu_cards_from_raw_recent(
    payload: Any, lane_map: Mapping[str, str], lane_default: str = LANE_UNASSIGNED
) -> list[dict[str, Any]]:
    """Per-GPU cards (newest sample + trend of every charted reading) from a node's `/raw/recent` payload.

    The card's own fields are passed through as nvidia-smi wrote them (text). ``temperature_c``,
    ``power_limit_watts`` and the trend's temperature / memory / power are numbers or None.

    ``lane`` is the pool-derived label for the card's index (``pool_lane_map``), else
    ``lane_default``; ``lane_assigned`` says which. Shared with the urgent-curiosity evidence bundle
    (scripts/urgent_evidence.py)."""
    items = payload.get("items") or [] if isinstance(payload, dict) else []
    # orion-biometrics' /raw/recent iterates reversed(_RAW_RECENT) -- items[0]
    # is the newest sample, items[-1] the oldest.
    latest_gpus: list[dict[str, Any]] = []
    trend_by_index: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        raw = item.get("raw") or {}
        gpu_block = raw.get("gpu") if isinstance(raw, dict) else None
        gpus = gpu_block.get("gpus") if isinstance(gpu_block, dict) else None
        if not gpus:
            continue
        ts = item.get("timestamp")
        for gpu in gpus:
            idx = str(gpu.get("index") if gpu.get("index") is not None else gpu.get("gpu_index", ""))
            trend_by_index.setdefault(idx, []).append(
                {
                    "t": ts,
                    "utilization_gpu": gpu.get("utilization_gpu"),
                    "temperature_c": _gpu_num(gpu.get("temperature_gpu_c")),
                    "memory_used_mb": _gpu_num(gpu.get("memory_used_mb")),
                    "power_draw_watts": _gpu_num(gpu.get("power_draw_watts")),
                }
            )
        if not latest_gpus:
            latest_gpus = gpus  # first item encountered is the most recent

    cards = []
    for gpu in latest_gpus:
        idx = str(gpu.get("index") if gpu.get("index") is not None else gpu.get("gpu_index", ""))
        cards.append(
            {
                "index": idx,
                "name": gpu.get("name") or gpu.get("gpu_name"),
                "lane": lane_map.get(idx, lane_default),
                "lane_assigned": idx in lane_map,
                "utilization_gpu": gpu.get("utilization_gpu"),
                "memory_used_mb": gpu.get("memory_used_mb"),
                "memory_total_mb": gpu.get("memory_total_mb"),
                "power_draw_watts": gpu.get("power_draw_watts"),
                "power_limit_watts": _gpu_num(gpu.get("power_limit_watts")),
                "temperature_c": _gpu_num(gpu.get("temperature_gpu_c")),
                "processes": gpu.get("processes") or [],
                "trend": list(reversed(trend_by_index.get(idx, []))),
            }
        )
    return cards


# --- /gpu_history ---------------------------------------------------------
# Per-card temperature, power and memory over 24h / 3d / 7d, from the keys every node already
# writes into orion_biometrics_summary.measurements (gpu{index}_temp_c, _watts, _mem_used_mb,
# _mem_total_mb: orion/telemetry/biometrics_pipeline.py). Utilization is not stored per card, so
# it has no history here: the live window (/gpu) is its only source.

#: measurements key suffix -> the name the GPU cards and the live trend use for that reading.
GPU_HISTORY_METRICS: dict[str, str] = {
    "temp_c": "temperature_c",
    "watts": "power_draw_watts",
    "mem_used_mb": "memory_used_mb",
}
_GPU_HISTORY_KEY_PATTERN = r"^gpu([0-9]+)_(temp_c|watts|mem_used_mb|mem_total_mb)$"
_GPU_HISTORY_KEY_RE = re.compile(_GPU_HISTORY_KEY_PATTERN)
#: Points per series. A chart is a few hundred pixels wide; more points than that draw a solid
#: block. 288 is one point per 5 minutes over 24h.
GPU_HISTORY_MAX_POINTS = 288
#: Nodes publish a summary about every 30 s; a bucket is never narrower than that.
GPU_HISTORY_MIN_BUCKET_SEC = 30.0
#: How far ahead of Hub's clock a node's stamp may run and still count as "just now". Without it
#: a node a few seconds fast would lose its newest reading. Further ahead is a broken clock: the
#: row is left out and logged.
GPU_HISTORY_CLOCK_AHEAD_OK_SEC = 120.0

_gpu_history_query: Callable[..., Awaitable[Sequence[Mapping[str, Any]]]] | None = None


async def query_gpu_history_rows(*, node: str, hours: int) -> Sequence[Mapping[str, Any]]:
    """One row per summary: its time and only the per-card GPU keys of ``measurements``.

    Same TEXT-timestamp cutoff as query_channel_history_rows (see its docstring)."""
    from .cabinet_ambient_routes import biometrics_summary_cutoff

    cutoff = biometrics_summary_cutoff(_now_utc() - timedelta(hours=hours))
    pool = await _pg_pool()
    async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_SEC) as connection:
        rows = await connection.fetch(
            """
            SELECT
              timestamp AS t,
              (SELECT jsonb_object_agg(e.key, e.value)
                 FROM jsonb_each(measurements) e
                WHERE e.key ~ $3) AS m
            FROM orion_biometrics_summary
            WHERE node = $1
              AND timestamp >= $2
            ORDER BY timestamp ASC
            """,
            node,
            cutoff,
            _GPU_HISTORY_KEY_PATTERN,
        )
    return [{"t": row["t"], "m": row["m"]} for row in rows]


def gpu_history_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    hours: int,
    now: datetime,
    max_points: int = GPU_HISTORY_MAX_POINTS,
) -> tuple[list[dict[str, Any]], float, int]:
    """Per-card series from summary rows, averaged into equal time buckets.

    Returns ``(cards, bucket_sec, rows_too_far_ahead)``. Each point is ``{"t", "v", "max"}``: the middle of the
    bucket (never later than ``now``), its average value and its highest value (an average alone
    would hide a heat spike). Buckets are counted from the epoch, not from ``now``, so a hole
    stays where it is from one refresh to the next. A bucket with no reading has no point: an
    outage is a gap in the series and never a zero. A row stamped slightly after ``now`` counts as
    ``now``; one further ahead than GPU_HISTORY_CLOCK_AHEAD_OK_SEC is left out,
    logged and counted in the third value, so the page can say so.
    ``stats`` holds the raw low and high over the whole window."""
    bucket_sec = max(hours * 3600.0 / max_points, GPU_HISTORY_MIN_BUCKET_SEC)
    now_sec = now.timestamp()
    last_bucket = int(now_sec // bucket_sec)
    first_bucket = last_bucket - max(int(hours * 3600.0 / bucket_sec), 1) + 1
    too_far_ahead = 0
    # cells[card][suffix][bucket] = [value sum, count, max, min]
    cells: dict[int, dict[str, dict[int, list[float]]]] = {}
    totals: dict[int, float] = {}
    for row in rows:
        measurements = row.get("m")
        if isinstance(measurements, str):  # asyncpg hands jsonb back as text
            try:
                measurements = json.loads(measurements)
            except ValueError:
                continue
        if not isinstance(measurements, Mapping):
            continue
        try:
            at = _parse_db_timestamp(row.get("t"))
        except Exception:  # noqa: BLE001 -- one unreadable timestamp must not blank the chart
            continue
        at_sec = at.timestamp()
        if at_sec - now_sec > GPU_HISTORY_CLOCK_AHEAD_OK_SEC:
            too_far_ahead += 1
            continue
        bucket = int(min(at_sec, now_sec) // bucket_sec)
        if bucket < first_bucket:
            continue
        for key, raw in measurements.items():
            match = _GPU_HISTORY_KEY_RE.match(str(key))
            value = _gpu_num(raw)
            if match is None or value is None:
                continue
            card, suffix = int(match.group(1)), match.group(2)
            if suffix == "mem_total_mb":
                totals[card] = value  # rows are oldest first: the newest total wins
                continue
            cell = cells.setdefault(card, {}).setdefault(suffix, {}).get(bucket)
            if cell is None:
                cells[card][suffix][bucket] = [value, 1.0, value, value]
            else:
                cell[0] += value
                cell[1] += 1.0
                cell[2] = max(cell[2], value)
                cell[3] = min(cell[3], value)

    if too_far_ahead:
        logger.warning("GPU history left out %d row(s) stamped after now: a node's clock runs ahead", too_far_ahead)

    cards: list[dict[str, Any]] = []
    for card in sorted(cells):
        series: dict[str, list[dict[str, Any]]] = {}
        stats: dict[str, dict[str, float]] = {}
        for suffix, name in GPU_HISTORY_METRICS.items():
            buckets = cells[card].get(suffix)
            if not buckets:
                continue
            series[name] = [
                {
                    "t": datetime.fromtimestamp(min((bucket + 0.5) * bucket_sec, now_sec), tz=timezone.utc)
                    .isoformat().replace("+00:00", "Z"),
                    "v": round(cell[0] / cell[1], 2),
                    "max": cell[2],
                }
                for bucket, cell in sorted(buckets.items())
            ]
            stats[name] = {
                "min": min(cell[3] for cell in buckets.values()),
                "max": max(cell[2] for cell in buckets.values()),
            }
        if series:
            cards.append(
                {"index": str(card), "memory_total_mb": totals.get(card), "series": series, "stats": stats}
            )
    return cards, bucket_sec, too_far_ahead


@router.get("/gpu_history")
async def api_biometrics_preview_gpu_history(
    node: str = Query(...), window: str = Query("24h")
) -> Dict[str, Any]:
    nid = _validate_node(node)
    try:
        hours = parse_window(window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    base = {"node": nid, "window": window}
    query = _gpu_history_query or query_gpu_history_rows
    try:
        rows = await query(node=nid, hours=hours)
        # A week of circe is ~20,000 rows and ~0.85 s of plain Python to bucket: off the event
        # loop, or every other Hub request (chat streams included) waits behind it.
        cards, bucket_sec, clock_ahead_rows = await asyncio.to_thread(
            gpu_history_from_rows, rows, hours=hours, now=_now_utc()
        )
    except Exception as exc:  # noqa: BLE001 -- the tab says "history unavailable", it does not 500
        logger.warning("Biometrics preview GPU history unavailable for %s: %s", nid, exc)
        return {"ok": False, **base, "cards": [], "error": "history_unavailable"}
    # ok means the read worked. No cards then means nothing was recorded in the window, which
    # is a different fact from "history unavailable" (the error above).
    return {"ok": True, **base, "bucket_sec": bucket_sec, "clock_ahead_rows": clock_ahead_rows, "cards": cards}
