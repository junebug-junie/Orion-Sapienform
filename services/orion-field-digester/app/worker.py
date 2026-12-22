from __future__ import annotations

import asyncio
from typing import Any
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.field_coherence import check_field_coherence
from orion.field.queue_contention import (
    SOURCE_DURABLE,
    SOURCE_GPU_POOL,
    SOURCE_SEED,
    ewma_alpha,
)

from app.digestion.diffusion import get_learned_store
from app.digestion.queue_contention import (
    default_queue_contention_age_readers,
    default_queue_contention_readers,
)
from app.graph.lattice import load_lattice
from app.health_monitor import HealthMonitor
from app.ingest.state_deltas import Perturbation, delta_to_perturbations
from app.settings import get_settings
from app.store import FieldDigesterStore, PendingDelta
from app.tensor.field_state import empty_field_state, new_tick_id
from app.tensor.reconcile import reconcile_field_state_with_lattice
from app.tensor.update_rules import run_digestion_tick
from orion.substrate.causal_geometry_producer import (
    MEASUREMENT_TIMEOUT_SECONDS,
    invalidate_in_flight_measurement,
    run_causal_geometry_production_cycle,
)
from orion.substrate.whole_body_structure_producer import (
    BACKLOG_RETRY_HOURS,
    STRUCTURE_TIMEOUT_SECONDS,
    list_stored_structure_hours,
    next_backlog_hour,
    run_structure_cycle,
)

# An hour whose last bus bucket is not stored yet is retried every 5 min, 4 tries in all
# (the hour is ~17 min old at the last one, which publishes anyway with a note).
STRUCTURE_CLOSE_ATTEMPTS = 4
STRUCTURE_CLOSE_RETRY_SECONDS = 300.0
# A failed load or a bus blip is retried the same way, so one blip does not leave a hole.
# A timeout is not: a 10-minute cycle retried 3 times would run into the next hour.
STRUCTURE_RETRY_STAGES = frozenset({"window_incomplete", "measurement", "publish"})

logger = logging.getLogger("orion.field.digester")

# The mood-arc anomaly scorer and the field_channel_corpus.v1 JSONL writer that
# fed its training were retired 2026-12-02 (#4310): the v4 scorer flagged 100%
# of windows every day, and nothing else read the corpus. Historical rows stay
# under /mnt/telemetry/field_channels/corpus/. See orion/mood_arc/docs/DESIGN.md.


def delta_digestion_enabled(target_kind: str, settings: Any) -> bool:
    """Per-lane field gates. The receipt cursor still moves past a gated-off
    delta, so it is dropped for good, not deferred: flipping a flag on only
    affects receipts written after the flip."""
    if target_kind == "transport_bus":
        return bool(settings.enable_transport_field_digestion)
    if target_kind == "llm_inference_node":
        return bool(settings.enable_llm_inference_field_digestion)
    if target_kind == "vision_organ":
        return bool(settings.enable_vision_organ_field_digestion)
    if target_kind == "rpc_delivery":
        return bool(settings.enable_rpc_delivery_field_digestion)
    if target_kind == "storage_write":
        return bool(settings.enable_storage_write_field_digestion)
    return True


class FieldDigesterWorker:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._store = FieldDigesterStore(self._settings.postgres_uri)
        self._lattice = load_lattice(Path(self._settings.lattice_path))
        self._health_monitor = HealthMonitor(self._store, self._settings)
        self._stop = asyncio.Event()
        self._causal_geometry_last_cycle: dict[str, Any] | None = None
        self._structure_last_cycle: dict[str, Any] | None = None
        # Hours this process deferred, and when. A stuck hour is not loaded again
        # until BACKLOG_RETRY_HOURS have passed. This dies with the process, so a
        # restart tries the hour again at once.
        self._structure_backlog_skip: dict[datetime, datetime] = {}

    async def start(self) -> None:
        asyncio.create_task(self._poll_loop(), name="field-digester-poll")
        asyncio.create_task(self._prune_loop(), name="field-digester-prune")
        asyncio.create_task(self._health_loop(), name="field-digester-health")
        asyncio.create_task(
            self._causal_geometry_producer_loop(), name="field-digester-causal-geometry-producer"
        )
        asyncio.create_task(
            self._structure_producer_loop(), name="field-digester-causal-geometry-structure"
        )
        asyncio.create_task(
            self._mind_atlas_loop(), name="field-digester-mind-atlas"
        )

    def causal_geometry_heartbeat_details(self) -> dict[str, Any]:
        """Fold last producer cycle into SystemHealthV1.details. Does not change status.

        A failed cycle still leaves the heartbeat `ok` (digestion ticks continue).
        Juniper is not paged from this key unless a consumer of details is added.
        """
        last = getattr(self, "_causal_geometry_last_cycle", None)
        out: dict[str, Any]
        if not last:
            out = {"causal_geometry": {"last_cycle": None}}
        else:
            out = {
                "causal_geometry": {
                    "ok": bool(last.get("ok")),
                    "stage": last.get("stage"),
                    "error": last.get("error"),
                    "elapsed_seconds": last.get("elapsed_seconds"),
                    "snapshot_published": last.get("snapshot_published"),
                }
            }
        structure = getattr(self, "_structure_last_cycle", None)
        out["causal_geometry_structure"] = (
            {"last_cycle": None}
            if not structure
            else {
                "ok": bool(structure.get("ok")),
                "stage": structure.get("stage"),
                "error": structure.get("error"),
                "structure_id": structure.get("structure_id"),
                "insufficient_data": structure.get("insufficient_data"),
                "elapsed_seconds": structure.get("elapsed_seconds"),
            }
        )
        return out

    async def stop(self) -> None:
        self._stop.set()

    async def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._tick)
            except Exception:
                logger.exception("field_digester_tick_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.receipt_poll_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _prune_tick(self) -> None:
        retention = float(self._settings.field_state_retention_hours)
        if retention > 0:
            deleted = self._store.prune_field_state(retention_hours=retention)
            if deleted:
                logger.info(
                    "field_state_pruned deleted=%d retention_hours=%.1f", deleted, retention
                )

        min_age = float(self._settings.field_applied_deltas_prune_min_age_hours)
        deleted_deltas = self._store.prune_applied_deltas(min_age_hours=min_age)
        if deleted_deltas:
            logger.info(
                "applied_deltas_pruned deleted=%d min_age_hours=%.1f",
                deleted_deltas,
                min_age,
            )

    async def _prune_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._prune_tick)
            except Exception:
                logger.exception("field_state_prune_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.field_state_prune_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _causal_geometry_producer_tick(self) -> None:
        if not self._settings.field_plasticity_producer_enabled:
            return
        result = run_causal_geometry_production_cycle(
            postgres_uri=self._settings.postgres_uri,
            topology_path=self._settings.lattice_path,
            field_edges=self._lattice.edges,
            store=get_learned_store(),
            bus_url=self._settings.orion_bus_url,
            bus_enabled=self._settings.orion_bus_enabled,
            service_name=self._settings.service_name,
            service_version=self._settings.service_version,
            node_name=self._settings.node_name,
            window_hours=self._settings.field_plasticity_producer_window_hours,
        )
        self._causal_geometry_last_cycle = result
        if result["ok"]:
            logger.info(
                "causal_geometry_production_cycle_completed snapshot_id=%s "
                "snapshot_published=%s insufficient_data=%s candidates_found=%d "
                "proposals_created=%d proposals_skipped_pending_duplicate=%d elapsed_seconds=%s",
                result["snapshot_id"],
                result["snapshot_published"],
                result["insufficient_data"],
                result["candidates_found"],
                result["proposals_created"],
                result["proposals_skipped_pending_duplicate"],
                result.get("elapsed_seconds"),
            )
        else:
            logger.warning(
                "causal_geometry_production_cycle_failed stage=%s error=%s elapsed_seconds=%s",
                result["stage"],
                result["error"],
                result.get("elapsed_seconds"),
            )

    async def _causal_geometry_producer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(self._causal_geometry_producer_tick),
                    timeout=float(MEASUREMENT_TIMEOUT_SECONDS) + 60.0,
                )
            except asyncio.TimeoutError:
                timeout_sec = float(MEASUREMENT_TIMEOUT_SECONDS) + 60.0
                invalidate_in_flight_measurement()
                self._causal_geometry_last_cycle = {
                    "ok": False,
                    "stage": "timeout",
                    "error": (
                        f"wait_for exceeded {timeout_sec}s; orphan to_thread may still "
                        "hold connections (asyncio.to_thread cannot cancel)"
                    ),
                    "snapshot_published": False,
                    "elapsed_seconds": timeout_sec,
                }
                logger.warning(
                    "causal_geometry_production_cycle_timeout timeout_sec=%s "
                    "orphan_thread_cannot_be_cancelled=true",
                    timeout_sec,
                )
            except Exception:
                logger.exception("field_digester_causal_geometry_producer_tick_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.field_plasticity_producer_interval_hours) * 3600.0,
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _structure_producer_tick(self, require_closed: bool = True) -> None:
        if not self._settings.causal_geometry_structure_enabled:
            return
        result = run_structure_cycle(
            require_closed=require_closed,
            postgres_uri=self._settings.postgres_uri,
            bus_url=self._settings.orion_bus_url,
            bus_enabled=self._settings.orion_bus_enabled,
            service_name=self._settings.service_name,
            service_version=self._settings.service_version,
            node_name=self._settings.node_name,
        )
        self._structure_last_cycle = result
        if result["ok"]:
            logger.info(
                "whole_body_structure_cycle_completed structure_id=%s insufficient_data=%s "
                "body_coupling_z=%s body_mind_coupling_z=%s elapsed_seconds=%s",
                result["structure_id"],
                result.get("insufficient_data"),
                result.get("body_coupling_z"),
                result.get("body_mind_coupling_z"),
                result.get("elapsed_seconds"),
            )
        else:
            logger.warning(
                "whole_body_structure_cycle_failed stage=%s error=%s elapsed_seconds=%s",
                result["stage"],
                result["error"],
                result.get("elapsed_seconds"),
            )

    async def _structure_producer_loop(self) -> None:
        """Hourly Layer 2 row. Sleeps to a few minutes past the next hour, so each row scores
        whole buckets that the bus mirror has already closed and sql-writer has stored."""
        while not self._stop.is_set():
            interval = max(60.0, float(self._settings.causal_geometry_structure_interval_minutes) * 60.0)
            now = time.time()
            wait = interval - (now % interval) + 120.0  # 2 min after the boundary
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=wait)
                break
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break
            await self._structure_hour()
            if self._stop.is_set():
                break
            await self._structure_backlog()

    async def _mind_atlas_loop(self) -> None:
        """Hourly mind-atlas window. Wakes a few minutes after the hour, like the structure row."""
        from orion.mind_atlas.cycle import run_mind_atlas_cycle

        while not self._stop.is_set():
            interval = max(60.0, float(self._settings.mind_atlas_reducer_interval_minutes) * 60.0)
            now = time.time()
            wait = interval - (now % interval) + 120.0
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=wait)
                break
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break
            try:
                result = await asyncio.to_thread(
                    run_mind_atlas_cycle,
                    enabled=bool(self._settings.mind_atlas_reducer_enabled),
                    postgres_uri=self._settings.postgres_uri,
                    bus_url=self._settings.orion_bus_url,
                    bus_enabled=bool(self._settings.orion_bus_enabled),
                    service_name=self._settings.service_name,
                    service_version=self._settings.service_version,
                    node_name=self._settings.node_name,
                )
            except Exception:
                logger.exception("mind_atlas_cycle_failed")
                continue
            if result.get("ok"):
                logger.info(
                    "mind_atlas_cycle_completed stage=%s published=%s windows=%s elapsed_seconds=%s",
                    result.get("stage"), result.get("published"), result.get("windows"),
                    result.get("elapsed_seconds"),
                )
            else:
                logger.warning(
                    "mind_atlas_cycle_failed stage=%s error=%s elapsed_seconds=%s",
                    result.get("stage"), result.get("error"), result.get("elapsed_seconds"),
                )

    async def _structure_backlog(self) -> None:
        """One missed or degraded hour from the last 48 h. Does not replace the live hour's heartbeat."""
        if not self._settings.causal_geometry_structure_enabled:
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._structure_backlog_tick),
                timeout=float(STRUCTURE_TIMEOUT_SECONDS),
            )
        except asyncio.TimeoutError:
            logger.warning("whole_body_structure_backlog_timeout timeout_sec=%s", STRUCTURE_TIMEOUT_SECONDS)
        except Exception:
            logger.exception("whole_body_structure_backlog_failed")

    def _structure_backlog_tick(self) -> None:
        if not self._settings.causal_geometry_structure_enabled:
            return
        now = datetime.now(timezone.utc)
        try:
            stored = list_stored_structure_hours(self._settings.postgres_uri, now=now)
        except Exception as exc:
            logger.warning("whole_body_structure_backlog_list_failed: %s", exc)
            return
        target = next_backlog_hour(
            stored.hours,
            now=now,
            skip=self._structure_backlog_blocked(now),
            first_window_end=stored.first_window_end,
        )
        if target is None:
            return
        result = run_structure_cycle(
            now=target + timedelta(minutes=2),
            require_closed=True,
            publish_degraded=False,
            postgres_uri=self._settings.postgres_uri,
            bus_url=self._settings.orion_bus_url,
            bus_enabled=self._settings.orion_bus_enabled,
            service_name=self._settings.service_name,
            service_version=self._settings.service_version,
            node_name=self._settings.node_name,
        )
        if result.get("published"):
            self._structure_backlog_forget(target)
            logger.info(
                "whole_body_structure_backlog_published structure_id=%s elapsed_seconds=%s",
                result.get("structure_id"),
                result.get("elapsed_seconds"),
            )
            return
        self._structure_backlog_remember(target, now)
        logger.info(
            "whole_body_structure_backlog_deferred window_end=%s stage=%s",
            target.isoformat(),
            result.get("stage"),
        )

    def _structure_backlog_blocked(self, now: datetime) -> set[datetime]:
        """Hours deferred recently enough that this cycle should not load them again."""
        raw = getattr(self, "_structure_backlog_skip", None)
        if not isinstance(raw, dict):
            raw = {}
        cutoff = now - timedelta(hours=BACKLOG_RETRY_HOURS)
        # Compare the timestamps directly. A test freezes `datetime` with a
        # subclass, so isinstance against that name would miss a real datetime.
        return {hour for hour, when in raw.items() if when > cutoff}

    def _structure_backlog_remember(self, target: datetime, now: datetime) -> None:
        raw = getattr(self, "_structure_backlog_skip", None)
        if not isinstance(raw, dict):
            raw = {}
        raw[target] = now
        self._structure_backlog_skip = raw

    def _structure_backlog_forget(self, target: datetime) -> None:
        raw = getattr(self, "_structure_backlog_skip", None)
        if isinstance(raw, dict):
            raw.pop(target, None)

    async def _structure_hour(self) -> None:
        """One hour's row: retry while the window is not closed, the load failed or the publish failed."""
        for attempt in range(STRUCTURE_CLOSE_ATTEMPTS):
            # The last try publishes even if the bus writer never caught up (with a note).
            await self._structure_attempt(require_closed=attempt < STRUCTURE_CLOSE_ATTEMPTS - 1)
            if (getattr(self, "_structure_last_cycle", None) or {}).get("stage") not in STRUCTURE_RETRY_STAGES:
                return
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=STRUCTURE_CLOSE_RETRY_SECONDS)
                return
            except asyncio.TimeoutError:
                continue

    async def _structure_attempt(self, *, require_closed: bool) -> None:
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._structure_producer_tick, require_closed),
                timeout=float(STRUCTURE_TIMEOUT_SECONDS),
            )
        except asyncio.TimeoutError:
            self._structure_last_cycle = {
                "ok": False,
                "stage": "timeout",
                "error": f"wait_for exceeded {STRUCTURE_TIMEOUT_SECONDS}s",
                "structure_id": None,
                "elapsed_seconds": float(STRUCTURE_TIMEOUT_SECONDS),
            }
            logger.warning("whole_body_structure_cycle_timeout timeout_sec=%s", STRUCTURE_TIMEOUT_SECONDS)
        except Exception:
            logger.exception("field_digester_structure_producer_tick_failed")

    async def _health_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._health_monitor.run_tick)
            except Exception:
                logger.exception("field_digester_health_check_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.health_check_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _tick(self) -> None:
        fetched = self._store.fetch_new_receipts(limit=50)
        if not fetched and not self._settings.enable_idle_tick:
            return

        now = datetime.now(timezone.utc)
        state = self._store.load_latest_field()
        if state is None:
            state = empty_field_state(
                lattice=self._lattice,
                now=now,
                tick_id=new_tick_id(),
            )
        state = reconcile_field_state_with_lattice(state, lattice=self._lattice)
        state.topology_loaded_from = self._settings.lattice_path
        state.topology_id = "orion_field_topology"
        state.topology_version = "v1"

        perturbations: list[Perturbation] = []
        pending_deltas: list[PendingDelta] = []
        for item in fetched:
            receipt = item.receipt
            for delta in receipt.state_deltas:
                if self._store.is_delta_applied(delta.delta_id):
                    continue
                if not delta_digestion_enabled(delta.target_kind, self._settings):
                    continue
                perturbations.extend(delta_to_perturbations(delta))
                pending_deltas.append(
                    PendingDelta(delta_id=delta.delta_id, receipt_id=receipt.receipt_id)
                )

        state.generated_at = now
        state.tick_id = new_tick_id()
        qc_alpha = ewma_alpha(
            dt_sec=self._settings.receipt_poll_interval_sec,
            half_life_sec=self._settings.field_queue_contention_half_life_sec,
        )
        qc_readers = default_queue_contention_readers(self._store)
        qc_age_readers = default_queue_contention_age_readers(self._store)
        qc_expected_wait = {
            SOURCE_SEED: self._settings.field_queue_contention_seed_expected_wait_sec,
            SOURCE_DURABLE: self._settings.field_queue_contention_durable_expected_wait_sec,
            SOURCE_GPU_POOL: self._settings.field_queue_contention_gpu_pool_expected_wait_sec,
        }
        run_digestion_tick(
            state,
            perturbations=perturbations,
            decay_rate=self._settings.biometrics_field_decay_rate,
            diffusion_rate=self._settings.biometrics_field_diffusion_rate,
            staleness_threshold_sec=self._settings.field_decay_staleness_threshold_sec,
            store=self._store,
            significance_window_seconds=self._settings.field_significance_window_seconds,
            significance_check_interval_sec=self._settings.field_significance_check_interval_sec,
            queue_contention_alpha=qc_alpha,
            queue_contention_floor=self._settings.field_queue_contention_floor,
            queue_contention_readers=qc_readers,
            queue_contention_age_readers=qc_age_readers,
            queue_contention_expected_wait_sec=qc_expected_wait,
        )

        for node_id, suspicion in check_field_coherence(state).items():
            state.node_vectors.setdefault(node_id, {})["field_coherence_warning"] = suspicion
            # field_coherence_warning is a NODE_DECAY_CHANNELS entry (decay.py)
            # but is written here directly rather than through
            # apply_perturbations() -- must record the same
            # node_vector_updated_at stamp, or this channel silently never
            # gets the 2026-07-17 decay-hold fix and keeps decaying every
            # tick unconditionally (found by code review, confirmed live
            # trace: a node that clears suspicion for one tick then decays
            # its last warning value every 2s from then on, reproducing the
            # exact sawtooth this fix exists to eliminate).
            state.node_vector_updated_at.setdefault(node_id, {})["field_coherence_warning"] = state.generated_at

        if not fetched:
            self._store.save_field(state)
            return

        last = fetched[-1]
        self._store.commit_digest_tick(
            state=state,
            pending_deltas=pending_deltas,
            cursor_receipt_id=last.receipt.receipt_id,
            cursor_created_at=last.created_at,
        )
