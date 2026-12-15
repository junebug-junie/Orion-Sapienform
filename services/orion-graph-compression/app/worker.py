from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import yaml

import app.settings as _app_settings
from app.clustering.leiden import build_graph_from_triples, leiden_cluster
from app.clustering.region_builder import build_region
from app.federators.episodic import EpisodicFederator
from app.federators.episodic_falkor import FalkorEpisodicFederator
from app.federators.substrate_falkor import FalkorSubstrateFederator
from orion.rest_mode.state import LLM_HOST
from orion.rest_mode.store import RestReader

if TYPE_CHECKING:
    from orion.core.bus.async_service import OrionBusAsync
    from app.store import CompressionStore

logger = logging.getLogger("orion.graph-compression.worker")


class CompressionWorker:
    def __init__(
        self,
        *,
        store: "CompressionStore",
        bus: "OrionBusAsync",
    ) -> None:
        self._settings = _app_settings.get_settings()
        self._store = store
        self._bus = bus
        self._rest = RestReader(self._settings.orion_bus_url)
        self._stop = asyncio.Event()
        self._policy = self._load_policy()
        # Captured in start() so the sync _tick thread can schedule async bus
        # emits back onto the running event loop. None outside the running app
        # (e.g. unit tests calling _tick directly), in which case emits are skipped.
        self._loop: asyncio.AbstractEventLoop | None = None
        # Shared LLM token budget for the current tick (reset each tick).
        self._llm_budget_remaining: int = 0

    def _load_policy(self) -> dict[str, Any]:
        try:
            return yaml.safe_load(Path(self._settings.compression_policy_path).read_text())
        except Exception as exc:
            logger.warning("policy_load_failed reason=%s — using defaults", exc)
            return {"clustering": {"resolution": 1.0, "n_iterations": 10, "min_community_size": 3, "max_communities_per_scope": 20}}

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        asyncio.create_task(self._poll_loop(), name="graph-compression-poll")

    async def stop(self) -> None:
        self._stop.set()

    async def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._tick)
            except Exception:
                logger.exception("compression_tick_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.compression_poll_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _tick(self) -> None:
        if not self._settings.enable_compression_runtime:
            return
        if self._settings.enable_llm_summaries and LLM_HOST in self._rest.refresh_sync():
            # A region summarised now would keep a structural stand-in: nothing redoes it. The queue waits for the wake.
            logger.info("compression_tick_skipped reason=host_resting host=%s", LLM_HOST)
            return

        items = self._store.drain_stale_queue(batch_size=self._settings.compression_batch_size)
        if not items:
            return

        # LLM token budget is shared across every scope processed this tick.
        self._llm_budget_remaining = int(self._settings.compression_llm_budget_per_tick)

        scopes_to_process = list({item.get("scope") for item in items if item.get("scope")})
        if not scopes_to_process:
            scopes_to_process = ["episodic", "substrate"]

        for scope in scopes_to_process:
            try:
                self._process_scope(scope=scope)
            except Exception:
                logger.exception("scope_process_failed scope=%s", scope)

        queue_ids = [item["id"] for item in items if "id" in item]
        self._store.delete_stale_queue_items(queue_ids)
        logger.info("compression_tick_complete scopes=%s queue_items_drained=%d", scopes_to_process, len(queue_ids))

    def _process_scope(self, *, scope: str) -> None:
        cluster_cfg = (self._policy or {}).get("clustering", {})
        resolution = float(cluster_cfg.get("resolution", 1.0))
        n_iter = int(cluster_cfg.get("n_iterations", 10))
        min_size = int(cluster_cfg.get("min_community_size", 3))
        max_communities = int(cluster_cfg.get("max_communities_per_scope", 20))

        s = _app_settings.get_settings()

        federator_kwargs = dict(
            query_url=s.rdf_store_query_url,
            user=s.rdf_store_user,
            password=s.rdf_store_pass,
            timeout_sec=s.rdf_store_timeout_sec,
        )

        if scope == "episodic":
            triples = EpisodicFederator(**federator_kwargs).fetch()
            if s.graph_compression_episodic_falkor_enabled:
                # Additive, not a swap: FalkorEpisodicFederator only covers
                # the orion_recall (ChatTurn/Tag/Entity/CollapseEvent) slice
                # of what the SPARQL federator reads. cognition/metacog have
                # no Falkor equivalent at all (dead writers, frozen history).
                # orion:chat:social and orion:collapse were both retired from
                # the SPARQL side entirely, 2026-07-23 -- not "pending Falkor
                # coverage," just gone (social: live-verified pure redundancy
                # with Postgres social_room_turns; collapse: live-verified
                # exactly 0 triples ever, a real producer's write path that
                # simply never fired -- see episodic.py's own comment for the
                # gate it traced). See episodic_falkor.py's docstring for the
                # live coverage numbers. Union so verifying the rest of this live can
                # never regress existing clustering signal.
                triples = list(set(triples) | set(FalkorEpisodicFederator().fetch()))
            kind = "community"
        elif scope == "substrate":
            # SPARQL SubstrateFederator retired 2026-07-23: live-verified dead
            # (orion:substrate frozen at 126 stale triples, zero active writers
            # anywhere in the repo since substrate-runtime moved Falkor-primary
            # in PR #1153). FalkorSubstrateFederator is now the sole source --
            # if the flag is off, this scope simply produces no clusters,
            # rather than falling back to SPARQL data already confirmed dead.
            triples = FalkorSubstrateFederator().fetch() if s.graph_compression_substrate_falkor_enabled else []
            # Default substrate clusters to "hotspot". We do not (yet) detect
            # genuine contradictions, so we must not blanket-label every cluster
            # "contradiction" — that would spuriously flood substrate mutation
            # pressure. Contradiction detection is a future enhancement.
            kind = "hotspot"
        else:
            return

        if not triples:
            logger.debug("scope_empty scope=%s — skipping", scope)
            return

        G = build_graph_from_triples(triples)
        communities = leiden_cluster(G, resolution=resolution, n_iterations=n_iter)
        communities = [c for c in communities if len(c) >= min_size][:max_communities]

        if not communities:
            logger.debug("no_viable_communities scope=%s nodes=%d", scope, G.number_of_nodes())
            return

        from app.writer import CompressionWriter
        writer = CompressionWriter(
            update_url=s.rdf_store_update_url,
            user=s.rdf_store_user,
            password=s.rdf_store_pass,
            timeout_sec=s.rdf_store_timeout_sec,
            bus=self._bus,
            service_name=s.service_name,
            service_version=s.service_version,
            channel_events=s.channel_graph_compression_events,
            channel_pressure=s.channel_substrate_mutation_pressure,
        )

        summarizer = self._build_summarizer(s)
        llm_n = 0
        structural_n = 0
        llm_attempted = 0

        for community in communities:
            # Count an attempt before the call. Budget drops only after a
            # successful llm sentence, so a later structural row can be the
            # budget running out rather than cortex failing.
            if summarizer is not None and self._can_use_llm():
                llm_attempted += 1
            summary, summary_kind = self._summarize_community(
                summarizer=summarizer, scope=scope, kind=kind, community=community
            )
            if summary_kind == "llm":
                llm_n += 1
            else:
                structural_n += 1
            salience = min(1.0, len(community) / max(1, G.number_of_nodes()))
            region = build_region(
                nodes=community,
                scope=scope,
                kind=kind,
                summary=summary,
                summary_kind=summary_kind,
                salience=salience,
                trust_tier="unverified",
                compression_version="1.0.0",
            )
            write_ok = writer.write(region)
            # Persist the artifact index regardless of Fuseki write outcome:
            # Postgres is the source of truth for which regions exist; the
            # Fuseki copy is best-effort and may be unavailable (degraded mode).
            self._store.upsert_artifact(
                region_id=region.region_id,
                scope=region.scope,
                kind=region.kind,
                summary_kind=region.summary_kind,
                salience=region.salience,
                trust_tier=region.trust_tier,
                compression_version=region.compression_version,
                generated_at=region.generated_at,
                stale=not write_ok,
            )
            if write_ok:
                self._emit_events(writer, region)
            logger.info(
                "region_written region_id=%s scope=%s kind=%s summary_kind=%s nodes=%d fuseki_ok=%s",
                region.region_id, scope, kind, summary_kind, len(community), write_ok,
            )

        logger.info(
            "compression_summary_kinds scope=%s llm=%d structural=%d llm_attempted=%d",
            scope, llm_n, structural_n, llm_attempted,
        )
        if llm_attempted and llm_n == 0:
            logger.warning(
                "compression_summaries_all_structural scope=%s regions=%d llm_attempted=%d",
                scope, structural_n, llm_attempted,
            )

    def _build_summarizer(self, s: Any):
        """Construct a RegionSummarizer when LLM summarization is viable, else None."""
        if not self._can_use_llm():
            return None
        from app.summarizer import RegionSummarizer

        return RegionSummarizer(
            bus=self._bus,
            request_channel=s.cortex_request_channel,
            result_prefix=s.cortex_result_prefix,
            service_name=s.service_name,
            service_version=s.service_version,
            max_tokens=s.compression_max_tokens_per_summary,
            timeout_sec=float(s.compression_llm_timeout_sec),
        )

    def _can_use_llm(self) -> bool:
        """LLM summaries require the feature flag, a bus, a running loop, and budget."""
        return (
            bool(self._settings.enable_llm_summaries)
            and self._bus is not None
            and self._loop is not None
            and self._llm_budget_remaining >= int(self._settings.compression_max_tokens_per_summary)
        )

    def _summarize_community(
        self, *, summarizer: Any, scope: str, kind: str, community: Any
    ) -> tuple[str, str]:
        """Return (summary_text, summary_kind). Asks cortex when budget allows,
        otherwise a deterministic structural summary. Always falls back to
        structural on any error so the tick never fails on summarization."""
        structural = f"[structural] {scope} {kind} cluster: {len(community)} nodes."
        if summarizer is None or not self._can_use_llm():
            return structural, "structural"
        try:
            fut = asyncio.run_coroutine_threadsafe(
                summarizer.summarize(scope=scope, kind=kind, nodes=community),
                self._loop,
            )
            text, summary_kind = fut.result(
                timeout=float(self._settings.compression_llm_timeout_sec) + 5.0
            )
            if summary_kind == "llm":
                self._llm_budget_remaining -= int(
                    self._settings.compression_max_tokens_per_summary
                )
            return text, summary_kind
        except Exception:
            logger.warning("community_summarize_failed scope=%s kind=%s", scope, kind)
            return structural, "structural"

    def _emit_events(self, writer: "CompressionWriter", region: Any) -> None:
        """Bridge the async post-write bus emit from the sync tick thread to the
        event loop. No-op when there is no bus or no running loop (unit tests)."""
        if self._bus is None or self._loop is None:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(
                writer.emit_post_write(region), self._loop
            )
            fut.result(timeout=float(self._settings.rdf_store_timeout_sec) + 5.0)
        except Exception:
            logger.warning("compression_emit_events_failed region_id=%s", region.region_id)
