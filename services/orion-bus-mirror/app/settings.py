from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from orion.schemas.bus_traffic import BUS_TRAFFIC_ROLLUP_BUCKET_SEC

from app.rate_rollup import DEFAULT_SILENCE_GAP_SEC


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ORION_BUS_URL: str = Field(default="redis://localhost:6379/0")
    NODE_NAME: str = Field(default="athena")
    SERVICE_NAME: str = Field(default="orion-bus-mirror")
    SERVICE_VERSION: str = Field(default="0.1.0")
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health), published on its own
    # independent bus connection. See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    HEARTBEAT_INTERVAL_SEC: float = Field(default=10.0)
    MIRROR_PATTERN: str = Field(default="orion:*")
    MIRROR_SQLITE_PATH: str = Field(default="/data/bus_mirror.sqlite")
    MIRROR_PARQUET_DIR: str = Field(default="/data/parquet")
    # Real, live-recurring failure this fixes: bus_events has no retention cap
    # at all. README's own "Status" section documents a prior incident where
    # this exact table grew to 98GB unattended before anyone noticed; found
    # again live 2026-07-24 (4.4GB and climbing, ~3.49M rows) while this
    # service was running for the bus-synaptic-graph arc -- the raw log keeps
    # growing in parallel with the bounded graph state that was supposed to
    # supersede it. Rows older than this are pruned on a
    # MIRROR_SQLITE_PRUNE_INTERVAL_SEC cadence (see main.py).
    MIRROR_SQLITE_RETENTION_HOURS: float = Field(default=24.0, gt=0.0)
    MIRROR_SQLITE_PRUNE_INTERVAL_SEC: float = Field(default=3600.0, gt=0.0)

    # Bus synaptic graph (Phase 1 of docs/superpowers/specs/2026-07-24-bus-vitality-field-signal-brainstorm.md's
    # "Big-swing direction"). Bounded, aggregated FalkorDB edges instead of the
    # raw-log SQLite path above -- additive, independently gated, off by default.
    MIRROR_GRAPH_ENABLED: bool = Field(default=False)
    # Hard-defaulted to the standard FalkorDB hostname (matching every other
    # FALKORDB_URI consumer in this repo -- orion-recall, orion-meta-tags,
    # orion-substrate-runtime, etc.) rather than falling back to ORION_BUS_URL
    # if unset. Falling back to the bus URL would silently point GRAPH.QUERY
    # calls at the pub/sub Redis instead of FalkorDB -- caught in review.
    FALKORDB_URI: str = Field(default="redis://orion-athena-falkordb:6379")
    FALKORDB_BUS_GRAPH: str = Field(default="orion_bus_synapse")
    # Bounded TTL for the in-memory correlation_id -> (organ, epoch) lookup used
    # to derive CAUSALLY_FOLLOWED_BY edges. Entries older than this are evicted
    # so the table can't grow unboundedly under full-tilt "orion:*" traffic --
    # the same O(N)-growth failure class this repo has hit before (see
    # feedback_substrate_performance / feedback_execution_merge_cap memories).
    MIRROR_GRAPH_CHAIN_TTL_SEC: float = Field(default=120.0)
    MIRROR_GRAPH_EWMA_ALPHA: float = Field(default=0.2, ge=0.0, le=1.0)

    # Phase 2: in-flight/long-running chain visibility. Threshold is
    # deliberately well below MIRROR_GRAPH_CHAIN_TTL_SEC's default (120s) so a
    # genuinely slow, still-active multi-hop chain gets flagged before it
    # would ever be evicted as stale.
    MIRROR_GRAPH_INFLIGHT_LOG_INTERVAL_SEC: float = Field(default=30.0)
    MIRROR_GRAPH_LONG_RUNNING_THRESHOLD_SEC: float = Field(default=30.0)
    # Caps payload.steps[] processing per envelope -- a buggy/adversarial
    # producer sending a huge steps array would otherwise hold up the mirror's
    # graph queue for the full duration of writing that many edges
    # sequentially (found in review). Real cognition traces have a handful
    # of steps; 200 is generous headroom, not a tuned real-world ceiling.
    MIRROR_GRAPH_MAX_VERB_STEPS: int = Field(default=200, ge=1)

    # Five-minute bus traffic rollup (Patch 1 of
    # docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md). Publishes one
    # BusTrafficRollupV1 per closed bucket on orion:bus:traffic:rollup; orion-sql-writer
    # stores it in bus_traffic_rollup_5m. Independent of MIRROR_GRAPH_ENABLED.
    MIRROR_TRAFFIC_ROLLUP_ENABLED: bool = Field(default=True)
    # Seconds without any message after which the mirror was not listening: the buckets on
    # both sides are marked partial. A closed bucket waits this long before it is published.
    MIRROR_SILENCE_GAP_SEC: float = Field(default=DEFAULT_SILENCE_GAP_SEC, gt=0.0, lt=BUS_TRAFFIC_ROLLUP_BUCKET_SEC)

    # Thought paths (mind atlas Patch 1, PR #4942). A segment is kept after one
    # cross-organ hop, closed after this many quiet seconds, and published as a
    # batch on orion:bus:tract. The batch size (500) is fixed in code.
    MIRROR_TRACT_ENABLED: bool = Field(default=True)
    MIRROR_TRACT_IDLE_SEC: float = Field(default=120.0, gt=0)
    MIRROR_TRACT_SWEEP_SEC: float = Field(default=10.0, gt=0)
    MIRROR_TRACT_MAX_STEPS: int = Field(default=200, ge=2)
    MIRROR_TRACT_BATCH_SEC: float = Field(default=60.0, gt=0)
    MIRROR_TRACT_MAX_PENDING: int = Field(default=2000, ge=1)


settings = Settings()
