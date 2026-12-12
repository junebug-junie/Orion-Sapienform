"""One closed hour of the mind atlas, plus the 6 h and 1 d windows when they close.

Run from orion-field-digester. The tick waits until a couple of minutes past
the hour, so the bus mirror's 5-minute buckets for that hour are stored.
Never raises.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

from orion.mind_atlas.contacts import GRAIN_SECONDS, floor_time
from orion.mind_atlas.enrich import enrich_tracts, first_publishers
from orion.mind_atlas.load import load_previous, load_span
from orion.mind_atlas.publish import publish_batches, wrap_batch
from orion.mind_atlas.reduce import build_window
from orion.schemas.mind_atlas import ENRICHMENT_BATCH_KIND, ENRICHMENT_BATCH_LIMIT

logger = logging.getLogger(__name__)


def run_mind_atlas_cycle(
    *,
    enabled: bool,
    now: datetime | None = None,
    postgres_uri: str = "",
    bus_url: str = "",
    bus_enabled: bool = True,
    service_name: str = "orion-field-digester",
    service_version: str = "0.1.0",
    node_name: str = "athena",
    loader=None,
    previous_loader=None,
    publisher=None,
) -> dict:
    started = time.monotonic()
    if not enabled:
        return _done("disabled", ok=True, started=started)
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    end = floor_time(moment, "1h")
    grains = _grains(end)
    span_start = min(start for _, start, _ in grains)
    load = loader or (lambda start, stop: load_span(postgres_uri, start, stop))
    prev = previous_loader or (lambda grain, start: load_previous(postgres_uri, grain, start))
    try:
        bundle = load(span_start, end)
    except Exception as exc:
        logger.warning("mind_atlas_load_failed: %s", exc)
        return _done("load", ok=False, started=started, error=str(exc))
    try:
        bodies = _bodies(bundle, grains, prev, node_name)
    except Exception as exc:
        logger.warning("mind_atlas_reduce_failed: %s", exc)
        return _done("reduce", ok=False, started=started, error=str(exc))
    send = publisher or (
        lambda batches: publish_batches(
            batches, bus_url=bus_url, bus_enabled=bus_enabled,
            service_name=service_name, service_version=service_version, node_name=node_name,
        )
    )
    result = send(bodies)
    out = _done("completed" if result.get("ok") else "publish", ok=bool(result.get("ok")), started=started)
    out["published"] = int(result.get("published") or 0)
    out["error"] = result.get("error")
    out["windows"] = [grain for grain, _, _ in grains]
    return out


def _grains(end: datetime) -> list[tuple[str, datetime, datetime]]:
    grains = [("1h", end - timedelta(hours=1), end)]
    if end.hour % 6 == 0:
        grains.append(("6h", end - timedelta(hours=6), end))
    if end.hour == 0:
        grains.append(("1d", end - timedelta(days=1), end))
    return grains


def _bodies(bundle: dict, grains, previous_loader, node: str) -> list[dict]:
    publishers = first_publishers(bundle.get("tracts") or [])
    failures = list(bundle.get("failures") or [])
    bodies: list[dict] = []
    for grain, start, end in grains:
        previous, edges = previous_loader(grain, start - timedelta(seconds=GRAIN_SECONDS[grain]))
        built = build_window(
            window_start=start,
            window_end=end,
            grain=grain,
            rollups=_between(bundle.get("rollups") or [], "bucket_start", start, end),
            calls=_between(bundle.get("calls") or [], "recorded_at", start, end),
            gpu_events=_between(bundle.get("gpu_events") or [], "generated_at", start, end),
            shown=_between(bundle.get("shown") or [], "shown_at", start, end),
            cites=_between(bundle.get("cites") or [], "cited_at", start, end),
            notifies=_between(bundle.get("notifies") or [], "created_at", start, end),
            mind_runs=_between(bundle.get("mind_runs") or [], "created_at_utc", start, end),
            durable=_between(bundle.get("durable") or [], "generated_at", start, end),
            tracts=_between(bundle.get("tracts") or [], "segment_started_at", start, end),
            first_publishers=publishers,
            previous=previous,
            previous_edges=edges,
            read_failures=failures,
            emit_5m=(grain == "1h"),
        )
        bodies.append(wrap_batch(built["window"], node=node))
        for batch in built["contact_batches"]:
            bodies.append(wrap_batch(batch, node=node))
    if "tracts" not in failures and "calls" not in failures:
        updates = enrich_tracts(
            _between(bundle.get("tracts") or [], "ended_at", grains[0][1], grains[0][2]),
            bundle.get("calls") or [],
            bundle.get("gpu_events") or [],
        )
        for chunk in _chunks(updates, ENRICHMENT_BATCH_LIMIT):
            bodies.append(wrap_batch(
                {"schema_version": ENRICHMENT_BATCH_KIND, "updates": chunk}, node=node,
            ))
    return bodies


def _between(rows: list[dict], key: str, start: datetime, end: datetime) -> list[dict]:
    kept = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        if start <= value.astimezone(timezone.utc) < end:
            kept.append(row)
    return kept


def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _done(stage: str, *, ok: bool, started: float, error: str | None = None) -> dict:
    return {
        "ok": ok,
        "stage": stage,
        "error": error,
        "published": 0,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
