"""The scheduled daily causal geometry measurement.

`run_causal_geometry_production_cycle()` measures how Orion's channels move
together, compares that with the designed field topology, and publishes the
result as a `CausalGeometrySnapshotV2` on the bus. orion-sql-writer stores it in
`causal_geometry_snapshots`. The caller is
`services/orion-field-digester/app/worker.py`'s `_causal_geometry_producer_loop`.

It measures and publishes only. It changes no field weight and proposes none.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from orion.substrate.causal_geometry_bus_publish import publish_snapshot
from orion.substrate.causal_geometry_channels import fetch_surprise_channels
from orion.substrate.causal_geometry_engine import (
    DEFAULT_BIOMETRICS_NODE,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_N_SURROGATES,
    DEFAULT_SEED,
    DEFAULT_TOP_EDGES,
    DEFAULT_WINDOW_HOURS,
    build_snapshot_v2,
    load_field_topology,
)
from orion.substrate.causal_geometry_links import load_links_twice

logger = logging.getLogger(__name__)

# Wall-clock cap for one measurement pass. The digester interval is 24h, so a
# multi-minute N^2 surrogate sweep is fine; a hang is not. Inner pairwise loop
# checks this deadline; loader queries set statement_timeout; the worker also
# wait_for's the thread slightly above it. `asyncio.to_thread` cannot cancel the
# orphan — `invalidate_in_flight_measurement()` makes a late cycle skip publish.
MEASUREMENT_TIMEOUT_SECONDS = 30 * 60

_MEASUREMENT_GENERATION = 0


def invalidate_in_flight_measurement() -> None:
    """Bump the generation so an abandoned to_thread cycle skips publish."""
    global _MEASUREMENT_GENERATION
    _MEASUREMENT_GENERATION += 1


def current_measurement_generation() -> int:
    return _MEASUREMENT_GENERATION


def run_causal_geometry_production_cycle(
    *,
    postgres_uri: str,
    topology_path: str,
    bus_url: str,
    bus_enabled: bool = True,
    service_name: str = "orion-field-digester",
    service_version: str = "0.1.0",
    node_name: str = "athena",
    window_hours: float = DEFAULT_WINDOW_HOURS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    n_surrogates: int = DEFAULT_N_SURROGATES,
    biometrics_node: str = DEFAULT_BIOMETRICS_NODE,
    seed: int = DEFAULT_SEED,
    top_n: int = DEFAULT_TOP_EDGES,
    now: datetime | None = None,
) -> Dict[str, Any]:
    """Measure observed-vs-designed field topology and publish the snapshot.

    Never raises -- every failure mode (Postgres unreachable, topology YAML
    missing/malformed) degrades to a returned summary dict with `ok: False` and
    an `error` string. A scheduled caller should log this summary, not propagate
    an exception into its own tick loop.
    """
    moment = now or datetime.now(timezone.utc)
    window_start = moment - timedelta(hours=window_hours)
    started = time.monotonic()
    deadline = started + float(MEASUREMENT_TIMEOUT_SECONDS)
    generation = current_measurement_generation()

    try:
        channels, table_row_counts, members = fetch_surprise_channels(
            postgres_uri, window_start, moment, biometrics_node=biometrics_node
        )
        try:
            links = load_links_twice(postgres_uri, window_start, moment)
        except Exception as exc:  # publish unfiltered; the snapshot's note says so
            logger.warning("causal_geometry_link_read_failed: %s", exc)
            links = None
        topology = load_field_topology(topology_path)
        snapshot, _pair_results = build_snapshot_v2(
            channels,
            topology,
            window_start=window_start,
            window_end=moment,
            min_samples=min_samples,
            n_surrogates=n_surrogates,
            seed=seed,
            table_row_counts=table_row_counts,
            top_n=top_n,
            deadline_monotonic=deadline,
            links=links,
            members=members,
        )
    except Exception as exc:
        logger.warning("causal_geometry_production_cycle_measurement_failed: %s", exc, exc_info=True)
        return {
            "ok": False,
            "stage": "measurement",
            "error": str(exc),
            "snapshot_id": None,
            "insufficient_data": None,
            "snapshot_published": False,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    if generation != current_measurement_generation():
        logger.warning(
            "causal_geometry_production_cycle_abandoned_after_timeout snapshot_id=%s",
            snapshot.snapshot_id,
        )
        return {
            "ok": False,
            "stage": "timeout_abandoned",
            "error": "measurement generation invalidated; orphan to_thread skipped publish",
            "snapshot_id": snapshot.snapshot_id,
            "insufficient_data": snapshot.insufficient_data,
            "snapshot_published": False,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    # Publishing is best-effort and must never fail the measurement cycle:
    # `publish_snapshot()` itself never raises (see
    # `causal_geometry_bus_publish.py`'s module docstring), but the result is
    # also guarded here in case of an unexpected error constructing the call.
    try:
        publish_result = publish_snapshot(
            bus_url=bus_url,
            bus_enabled=bus_enabled,
            snapshot=snapshot,
            service_name=service_name,
            service_version=service_version,
            node_name=node_name,
        )
        snapshot_published = bool(publish_result.get("ok"))
    except Exception as exc:  # pragma: no cover - defensive, publish_snapshot() itself never raises
        logger.warning("causal_geometry_production_cycle_snapshot_publish_unexpected_error: %s", exc, exc_info=True)
        snapshot_published = False

    return {
        "ok": True,
        "stage": "completed",
        "error": None,
        "snapshot_published": snapshot_published,
        "snapshot_id": snapshot.snapshot_id,
        "insufficient_data": snapshot.insufficient_data,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
