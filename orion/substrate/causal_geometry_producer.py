"""Causal Geometry v1, follow-up rung: the scheduled Phase A -> Phase B producer.

PR #1087 shipped Phase A (`scripts/causal_geometry_report.py`, observed-vs-
designed measurement) and Phase B (`field_topology_plasticity.py` +
`field_topology_learned_store.py`, HITL-gated weight-patch proposals), but
nothing ever called them together on a schedule -- the HITL proposal queue was
real but permanently empty. `orion/substrate/causal_geometry_engine.py` (Phase
A's core logic, extracted into an importable module) is new in this same
follow-up commit, alongside this module. This module is that missing link: one function,
`run_causal_geometry_production_cycle()`, that a periodic caller (see
`services/orion-field-digester/app/worker.py`'s `_causal_geometry_producer_loop`)
invokes to measure, propose, and enqueue.

This module only *proposes* into the HITL queue via `store.propose()`. It never
calls `store.adopt()` and never imports `orion.substrate.mutation_apply` --
same hard constraint as `field_topology_plasticity.py` itself.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from orion.schemas.field_state import FieldEdgeV1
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
from orion.substrate.field_topology_learned_store import FieldTopologyLearnedWeightsStore
from orion.substrate.field_topology_plasticity import (
    MIN_MEANINGFUL_DELTA,
    propose_field_topology_patches,
)
from orion.substrate.mutation_scoring import ClassSpecificScorer
from orion.substrate.mutation_trials import ReplayCorpusRegistry, SubstrateTrialRunner

logger = logging.getLogger(__name__)

# Stateless and cheap to construct -- a module-level singleton avoids rebuilding
# it every cycle. No replay corpus is registered for `field_topology_weight_patch`
# (confirmed: no `ReplayCorpusRegistry` anywhere in this repo has an entry for it),
# so `run_trial()` always short-circuits to `status="inconclusive"` with
# `notes=["missing_replay_corpus_or_baseline_metrics"]`. That is expected and
# correct: the point of wiring this in is that the trial step is genuinely
# invoked and its (honest, inconclusive) result is recorded on the proposal, not
# silently skipped. It must never gate or block enqueueing -- adoption is HITL,
# a trial result here is informational only.
_TRIAL_RUNNER = SubstrateTrialRunner(
    scorer=ClassSpecificScorer(),
    corpus_registry=ReplayCorpusRegistry(corpus_by_class={}, baseline_metric_ref_by_class={}),
)

# How many pending proposals to scan for de-duplication purposes. Generously
# above any realistic queue size (proposals only exist for diverging cap->cap
# edges with a real delta -- see MIN_MEANINGFUL_DELTA) so a legitimately large
# backlog can't cause a duplicate to slip through list_pending()'s own default
# limit of 50.
DEDUP_SCAN_LIMIT = 1000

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
    field_edges: List[FieldEdgeV1],
    store: FieldTopologyLearnedWeightsStore,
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
    min_meaningful_delta: float = MIN_MEANINGFUL_DELTA,
    now: datetime | None = None,
) -> Dict[str, Any]:
    """Measure observed-vs-designed field topology and enqueue new HITL proposals.

    Never raises -- every failure mode (Postgres unreachable, topology YAML
    missing/malformed, a candidate-building error) degrades to a returned
    summary dict with `ok: False` and an `error` string, exactly like
    `services/orion-field-digester/app/digestion/diffusion.py`'s
    `_load_learned_overlay()` degrades a read-path failure to an empty
    overlay. A scheduled caller should log this summary, not propagate an
    exception into its own tick loop.

    De-duplication: a proposal is only enqueued for an edge_ref that has no
    existing *pending* proposal already in the store (checked via
    `store.list_pending()`). An edge whose prior proposal was already adopted
    or rejected is eligible to be re-proposed if divergence still exists --
    only an in-flight pending proposal blocks a new one for the same edge.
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
            "candidates_found": 0,
            "proposals_created": 0,
            "proposals_skipped_pending_duplicate": 0,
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
            "candidates_found": 0,
            "proposals_created": 0,
            "proposals_skipped_pending_duplicate": 0,
            "snapshot_published": False,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    # Publishing is best-effort and must never fail the measurement/proposal
    # cycle -- `publish_snapshot()` itself never raises (see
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

    try:
        proposals = propose_field_topology_patches(
            snapshot, field_edges=field_edges, min_meaningful_delta=min_meaningful_delta
        )
        existing_pending_refs = {
            proposal.patch.target_ref for proposal in store.list_pending(limit=DEDUP_SCAN_LIMIT)
        }
        created = 0
        skipped = 0
        for proposal in proposals:
            if proposal.patch.target_ref in existing_pending_refs:
                skipped += 1
                continue
            trial = _TRIAL_RUNNER.run_trial(
                proposal=proposal,
                measured_metrics={"divergence_delta": abs(float(proposal.patch.patch.get("edge_weight_delta", 0.0)))},
            )
            proposal.notes.append(f"trial_status:{trial.status}")
            proposal.notes.extend(trial.notes)
            logger.info(
                "causal_geometry_proposal_trial_completed proposal_id=%s mutation_class=%s status=%s",
                proposal.proposal_id, trial.mutation_class, trial.status,
            )
            store.propose(proposal)
            # Two different capability channels can alias to the same physical
            # (source_id, target_id) edge (see causal_geometry_engine.build_divergence()'s
            # docstring) -- without this, two such candidates in one `proposals` list would
            # both pass the check above and both get enqueued, since existing_pending_refs
            # is otherwise only ever checked against the store's *pre-loop* state.
            existing_pending_refs.add(proposal.patch.target_ref)
            created += 1
    except Exception as exc:
        logger.warning("causal_geometry_production_cycle_proposal_stage_failed: %s", exc, exc_info=True)
        return {
            "ok": False,
            "stage": "proposal",
            "error": str(exc),
            "snapshot_id": snapshot.snapshot_id,
            "insufficient_data": snapshot.insufficient_data,
            "candidates_found": 0,
            "proposals_created": 0,
            "proposals_skipped_pending_duplicate": 0,
            "snapshot_published": snapshot_published,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    return {
        "ok": True,
        "stage": "completed",
        "error": None,
        "snapshot_published": snapshot_published,
        "snapshot_id": snapshot.snapshot_id,
        "insufficient_data": snapshot.insufficient_data,
        "candidates_found": len(proposals),
        "proposals_created": created,
        "proposals_skipped_pending_duplicate": skipped,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
