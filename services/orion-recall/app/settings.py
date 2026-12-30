# services/orion-recall/app/settings.py
from __future__ import annotations

import os
from typing import Optional

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Recall service settings.

    Source-of-truth precedence:
      1) Environment variables (docker-compose passes these explicitly)
      2) Local .env file (only for local dev / direct uvicorn runs)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Service Metadata ──────────────────────────────────────────────
    SERVICE_NAME: str = Field(default="recall", validation_alias=AliasChoices("SERVICE_NAME"))
    SERVICE_VERSION: str = Field(default="0.1.0", validation_alias=AliasChoices("SERVICE_VERSION"))
    NODE_NAME: str = Field(default="unknown", validation_alias=AliasChoices("NODE_NAME", "HOSTNAME"))
    PORT: int = Field(default=8260, validation_alias=AliasChoices("PORT"))

    # ── Orion Bus ─────────────────────────────────────────────────────
    ORION_BUS_ENABLED: bool = Field(default=True, validation_alias=AliasChoices("ORION_BUS_ENABLED"))
    ORION_BUS_ENFORCE_CATALOG: bool = Field(default=False, validation_alias=AliasChoices("ORION_BUS_ENFORCE_CATALOG"))
    ORION_BUS_URL: str = Field(
        default="redis://127.0.0.1:6379/0",
        validation_alias=AliasChoices("ORION_BUS_URL", "REDIS_URL"),
    )

    # RPC intake + reply + telemetry
    RECALL_BUS_INTAKE: str = Field(
        default="orion:exec:request:RecallService",
        validation_alias=AliasChoices("RECALL_BUS_INTAKE", "CHANNEL_RECALL_REQUEST"),
    )
    RECALL_BUS_REPLY_DEFAULT: str = Field(
        default="orion:exec:result:RecallService",
        validation_alias=AliasChoices("RECALL_BUS_REPLY_DEFAULT", "CHANNEL_RECALL_DEFAULT_REPLY_PREFIX"),
    )
    RECALL_BUS_TELEMETRY: str = Field(
        default="orion:recall:telemetry",
        validation_alias=AliasChoices("RECALL_BUS_TELEMETRY"),
    )

    # ── Chassis / Runtime ─────────────────────────────────────────────
    HEARTBEAT_INTERVAL_SEC: float = Field(default=10.0, validation_alias=AliasChoices("HEARTBEAT_INTERVAL_SEC"))
    ORION_HEALTH_CHANNEL: str = Field(default="orion:system:health", validation_alias=AliasChoices("ORION_HEALTH_CHANNEL"))
    ERROR_CHANNEL: str = Field(default="orion:system:error", validation_alias=AliasChoices("ERROR_CHANNEL"))
    SHUTDOWN_GRACE_SEC: float = Field(default=10.0, validation_alias=AliasChoices("SHUTDOWN_GRACE_SEC"))
    # When true, Rabbit handler runs concurrent requests (reduces head-of-line blocking on slow RPCs).
    RECALL_RABBIT_CONCURRENT_HANDLERS: bool = Field(
        default=False,
        validation_alias=AliasChoices("RECALL_RABBIT_CONCURRENT_HANDLERS"),
    )

    # ── Default Recall Behavior ───────────────────────────────────────
    RECALL_DEFAULT_MAX_ITEMS: int = Field(default=16, validation_alias=AliasChoices("RECALL_DEFAULT_MAX_ITEMS"))
    RECALL_DEFAULT_TIME_WINDOW_DAYS: int = Field(
        default=30, validation_alias=AliasChoices("RECALL_DEFAULT_TIME_WINDOW_DAYS")
    )
    RECALL_DEFAULT_MODE: str = Field(default="hybrid", validation_alias=AliasChoices("RECALL_DEFAULT_MODE"))
    RECALL_DEFAULT_PROFILE: str = Field(default="reflect.v1", validation_alias=AliasChoices("RECALL_DEFAULT_PROFILE"))

    # ── Source Toggles ────────────────────────────────────────────────
    RECALL_ENABLE_SQL_CHAT: bool = Field(default=True, validation_alias=AliasChoices("RECALL_ENABLE_SQL_CHAT"))
    RECALL_ENABLE_SQL_MIRRORS: bool = Field(default=True, validation_alias=AliasChoices("RECALL_ENABLE_SQL_MIRRORS"))
    RECALL_ENABLE_VECTOR: bool = Field(default=False, validation_alias=AliasChoices("RECALL_ENABLE_VECTOR"))
    RECALL_ENABLE_RDF: bool = Field(default=False, validation_alias=AliasChoices("RECALL_ENABLE_RDF"))

    # ── Postgres / SQL ────────────────────────────────────────────────
    RECALL_PG_DSN: str = Field(
        default="postgresql://orion_recall:@orion-athena-sql-db:5432/conjourney",
        validation_alias=AliasChoices("RECALL_PG_DSN", "POSTGRES_URI", "POSTGRES_DSN"),
    )

    # Chat history
    RECALL_SQL_CHAT_TABLE: str = Field(default="chat_history_log", validation_alias=AliasChoices("RECALL_SQL_CHAT_TABLE"))
    RECALL_SQL_CHAT_TEXT_COL: str = Field(default="prompt", validation_alias=AliasChoices("RECALL_SQL_CHAT_TEXT_COL"))
    RECALL_SQL_CHAT_RESPONSE_COL: str = Field(
        default="response", validation_alias=AliasChoices("RECALL_SQL_CHAT_RESPONSE_COL")
    )
    RECALL_SQL_CHAT_CREATED_AT_COL: str = Field(
        default="created_at", validation_alias=AliasChoices("RECALL_SQL_CHAT_CREATED_AT_COL")
    )
    RECALL_SQL_CHAT_ID_COL: str = Field(
        default="id", validation_alias=AliasChoices("RECALL_SQL_CHAT_ID_COL")
    )
    # AI Town chat-history table split (docs/superpowers/specs/
    # 2026-08-18-aitown-concept-graph-split-and-atlas-readability-design.md,
    # docs/superpowers/specs/2026-08-19-aitown-table-split-phase2-recall-migration-design.md).
    # AI-Town rows physically live here, column-for-column identical to
    # RECALL_SQL_CHAT_TABLE. NOT yet guaranteed to hold an id at most once
    # across the two tables as of 2026-08-19 -- orion-sql-writer's Phase 1
    # dual-write (additive, both tables, gated by
    # SQL_WRITER_AITOWN_DUAL_WRITE_ENABLED) is still the live write path on
    # `main`; a separate, not-yet-merged cutover PR retires it for routing
    # (exactly one table, real historical-row move). Every function in
    # sql_chat.py/sql_timeline.py/storage/sql_adapter.py that reads
    # RECALL_SQL_CHAT_TABLE for chat content also unions this table in --
    # see each call site for how it handles that (two-query merge for
    # id-batch lookups, accepted bounded duplicate risk for recency scans).
    RECALL_SQL_AITOWN_CHAT_TABLE: str = Field(
        default="aitown_chat_history_log", validation_alias=AliasChoices("RECALL_SQL_AITOWN_CHAT_TABLE")
    )
    # RDF chat-turn recall carries no usable graph timestamp (turns are written without one),
    # so it ignored the per-profile time window and surfaced months-old turns into reflective
    # recall. When enabled, RDF chat-turn candidates are joined back to chat_history_log and
    # dropped when older than the profile's sql_since_minutes (giving them the same window the
    # SQL chat/timeline backends already honor).
    RECALL_RDF_CHAT_WINDOW_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_RDF_CHAT_WINDOW_ENABLED")
    )

    # Collapse mirror base + semantic fields
    RECALL_SQL_MIRROR_TABLE: str = Field(default="collapse_mirror", validation_alias=AliasChoices("RECALL_SQL_MIRROR_TABLE"))
    RECALL_SQL_MIRROR_SUMMARY_COL: str = Field(default="summary", validation_alias=AliasChoices("RECALL_SQL_MIRROR_SUMMARY_COL"))
    RECALL_SQL_MIRROR_TRIGGER_COL: str = Field(default="trigger", validation_alias=AliasChoices("RECALL_SQL_MIRROR_TRIGGER_COL"))
    RECALL_SQL_MIRROR_OBSERVER_COL: str = Field(default="observer", validation_alias=AliasChoices("RECALL_SQL_MIRROR_OBSERVER_COL"))
    RECALL_SQL_MIRROR_OBSERVER_STATE_COL: str = Field(
        default="observer_state", validation_alias=AliasChoices("RECALL_SQL_MIRROR_OBSERVER_STATE_COL")
    )
    RECALL_SQL_MIRROR_FIELD_RESONANCE_COL: str = Field(
        default="field_resonance", validation_alias=AliasChoices("RECALL_SQL_MIRROR_FIELD_RESONANCE_COL")
    )
    RECALL_SQL_MIRROR_INTENT_COL: str = Field(default="intent", validation_alias=AliasChoices("RECALL_SQL_MIRROR_INTENT_COL"))
    RECALL_SQL_MIRROR_TYPE_COL: str = Field(default="type", validation_alias=AliasChoices("RECALL_SQL_MIRROR_TYPE_COL"))
    RECALL_SQL_MIRROR_ENTITY_COL: str = Field(
        default="emergent_entity", validation_alias=AliasChoices("RECALL_SQL_MIRROR_ENTITY_COL")
    )
    RECALL_SQL_MIRROR_MANTRA_COL: str = Field(default="mantra", validation_alias=AliasChoices("RECALL_SQL_MIRROR_MANTRA_COL"))
    RECALL_SQL_MIRROR_CAUSAL_ECHO_COL: str = Field(
        default="causal_echo", validation_alias=AliasChoices("RECALL_SQL_MIRROR_CAUSAL_ECHO_COL")
    )
    RECALL_SQL_MIRROR_TS_COL: str = Field(default="timestamp", validation_alias=AliasChoices("RECALL_SQL_MIRROR_TS_COL"))

    # Collapse enrichment
    RECALL_SQL_ENRICH_TABLE: str = Field(default="collapse_enrichment", validation_alias=AliasChoices("RECALL_SQL_ENRICH_TABLE"))
    RECALL_SQL_ENRICH_COLLAPSE_ID_COL: str = Field(
        default="collapse_id", validation_alias=AliasChoices("RECALL_SQL_ENRICH_COLLAPSE_ID_COL")
    )
    RECALL_SQL_ENRICH_TAGS_COL: str = Field(default="tags", validation_alias=AliasChoices("RECALL_SQL_ENRICH_TAGS_COL"))
    RECALL_SQL_ENRICH_ENTITIES_COL: str = Field(
        default="entities", validation_alias=AliasChoices("RECALL_SQL_ENRICH_ENTITIES_COL")
    )
    RECALL_SQL_ENRICH_SALIENCE_COL: str = Field(
        default="salience", validation_alias=AliasChoices("RECALL_SQL_ENRICH_SALIENCE_COL")
    )
    RECALL_SQL_ENRICH_TS_COL: str = Field(default="ts", validation_alias=AliasChoices("RECALL_SQL_ENRICH_TS_COL"))

    # ── Global Vector / RDF knobs ─────────────────────────────────────
    VECTOR_DB_HOST: str = Field(default="orion-athena-vector-db", validation_alias=AliasChoices("VECTOR_DB_HOST"))
    VECTOR_DB_PORT: int = Field(default=8000, validation_alias=AliasChoices("VECTOR_DB_PORT"))
    VECTOR_DB_COLLECTION: str = Field(default="orion_main_store", validation_alias=AliasChoices("VECTOR_DB_COLLECTION"))

    GRAPHDB_URL: str = Field(default="", validation_alias=AliasChoices("GRAPHDB_URL"))
    GRAPHDB_REPO: str = Field(default="collapse", validation_alias=AliasChoices("GRAPHDB_REPO"))
    GRAPHDB_USER: str = Field(default="admin", validation_alias=AliasChoices("GRAPHDB_USER"))
    GRAPHDB_PASS: str = Field(default="admin", validation_alias=AliasChoices("GRAPHDB_PASS"))

    # ── Vector backend (recall-specific overrides) ────────────────────
    # RECALL_VECTOR_COLLECTIONS removed 2026-08-14: vestigial dead config
    # left over from before the May 2026 vector amputation
    # (docs/superpowers/pr-reports/2026-05-29-orion-recall-vector-amputation-pr.md).
    # Recall's Chroma retrieval path was already deleted then
    # (RECALL_ENABLE_VECTOR defaults false above); this setting was only ever
    # echoed back by /debug/settings, never consumed by a live query path.
    RECALL_VECTOR_BASE_URL: Optional[str] = Field(default=None, validation_alias=AliasChoices("RECALL_VECTOR_BASE_URL"))
    RECALL_VECTOR_EMBEDDING_URL: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("RECALL_VECTOR_EMBEDDING_URL"),
    )
    RECALL_VECTOR_TIMEOUT_SEC: float = Field(default=5.0, validation_alias=AliasChoices("RECALL_VECTOR_TIMEOUT_SEC"))
    RECALL_VECTOR_MAX_ITEMS: int = Field(default=24, validation_alias=AliasChoices("RECALL_VECTOR_MAX_ITEMS"))
    RECALL_EXCLUDE_REJECTED: bool = Field(default=True, validation_alias=AliasChoices("RECALL_EXCLUDE_REJECTED"))
    RECALL_DURABLE_ONLY: bool = Field(default=False, validation_alias=AliasChoices("RECALL_DURABLE_ONLY"))
    # Recall V2 may consume enriched journal provenance emitted via pageindex query results.
    RECALL_V2_PAGEINDEX_URL: str = Field(
        default="http://orion-athena-pageindex:8384",
        validation_alias=AliasChoices("RECALL_V2_PAGEINDEX_URL"),
    )
    # Emit REC_TAPE RECALL debug dumps for top-N selected items.
    RECALL_DEBUG_DUMP_TOP_N: int = Field(default=0, validation_alias=AliasChoices("RECALL_DEBUG_DUMP_TOP_N"))

    # RECALL_MEMORY_GRAPH_SPARQL_ENABLED/NAMED_GRAPHS/TIMEOUT_SEC removed
    # 2026-07-22: already false live (dead code path), and the Fuseki
    # content it would have read turned out to be test-fixture pollution,
    # not real memory -- see orion/memory_graph/approve.py's docstring.

    # ── Memory cards (Postgres) ───────────────────────────────────────
    # 2026-07-21 memory-cards substrate spec, Item 1c: fetch_card_fragments
    # (cards_adapter.py) now scores via structured Postgres full-text search
    # (weighted tsvector + confidence multiplier + temporal-validity gate)
    # instead of live-embedding cosine similarity -- cards_embedding.py and
    # its per-call embedding caps (RECALL_CARDS_CANDIDATE_LIMIT,
    # RECALL_CARDS_MAX_NEW_EMBEDS_PER_CALL, RECALL_CARDS_EMBED_TIMEOUT_SEC,
    # RECALL_CARDS_EMBED_CONCURRENCY -- all added or tuned by PR #1225 to
    # bound that call) are deleted/removed entirely. RECALL_CARDS_TIMEOUT_SEC
    # and RECALL_CARDS_MAX_NEIGHBORS are kept: the former is still a
    # reasonable outer request guard, the latter still bounds the (unchanged)
    # neighbor-expansion loop.
    RECALL_ENABLE_CARDS: bool = Field(default=True, validation_alias=AliasChoices("RECALL_ENABLE_CARDS"))
    RECALL_CARDS_TIMEOUT_SEC: float = Field(default=8.0, validation_alias=AliasChoices("RECALL_CARDS_TIMEOUT_SEC"))
    RECALL_CARDS_MAX_NEIGHBORS: int = Field(default=6, validation_alias=AliasChoices("RECALL_CARDS_MAX_NEIGHBORS"))
    # Orphaned by this change: cards_adapter.py no longer does similarity
    # scoring, so this value is now read nowhere. Left in place (not on the
    # explicit removal list this PR was scoped to) -- safe to delete in a
    # follow-up.
    RECALL_CARDS_MIN_SIMILARITY: float = Field(
        default=0.32,
        validation_alias=AliasChoices("RECALL_CARDS_MIN_SIMILARITY"),
    )
    RECALL_INTENT_ROUTING_ENABLED: bool = Field(default=True, validation_alias=AliasChoices("RECALL_INTENT_ROUTING_ENABLED"))
    RECALL_VECTOR_EXCLUDE_COLLECTIONS: str = Field(
        default="",
        validation_alias=AliasChoices("RECALL_VECTOR_EXCLUDE_COLLECTIONS"),
    )
    RECALL_RENDER_BUDGET_INDICATOR: bool = Field(
        default=True,
        validation_alias=AliasChoices("RECALL_RENDER_BUDGET_INDICATOR"),
    )

    # ── Purpose-conditioned recall (PCR) ──────────────────────────────
    RECALL_PCR_ENABLED: bool = Field(default=True, validation_alias=AliasChoices("RECALL_PCR_ENABLED"))
    RECALL_SKIP_MAX_NOVELTY: float = Field(
        default=0.25, validation_alias=AliasChoices("RECALL_SKIP_MAX_NOVELTY")
    )
    RECALL_CONTINUITY_SQL_MINUTES: int = Field(
        default=120, validation_alias=AliasChoices("RECALL_CONTINUITY_SQL_MINUTES")
    )
    RECALL_CONTINUITY_RENDER_BUDGET: int = Field(
        default=1200, validation_alias=AliasChoices("RECALL_CONTINUITY_RENDER_BUDGET")
    )
    # Epic 4 self-echo bound on the continuity thread (app/continuity_authorship.py). Off =
    # measure and stamp only, render unchanged. Share = Orion chars / (Orion + Juniper chars).
    RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED")
    )
    RECALL_CONTINUITY_MAX_ORION_SHARE: float = Field(
        default=0.25, ge=0.0, le=0.95, validation_alias=AliasChoices("RECALL_CONTINUITY_MAX_ORION_SHARE")
    )
    RECALL_CONTINUITY_ORION_FLOOR_CHARS: int = Field(
        default=280, ge=0, validation_alias=AliasChoices("RECALL_CONTINUITY_ORION_FLOOR_CHARS")
    )
    # Same bound on the chat lines of the belief digest (app/belief_authorship.py, issue #4743).
    # Off = the author labels stay, the cap is off (stamp: bound_enabled false).
    RECALL_BELIEF_SELF_ECHO_BOUND_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_BELIEF_SELF_ECHO_BOUND_ENABLED")
    )
    RECALL_BELIEF_MAX_ORION_SHARE: float = Field(
        default=0.25, ge=0.0, le=0.95, validation_alias=AliasChoices("RECALL_BELIEF_MAX_ORION_SHARE")
    )
    RECALL_BELIEF_ORION_FLOOR_CHARS: int = Field(
        default=280, ge=0, validation_alias=AliasChoices("RECALL_BELIEF_ORION_FLOOR_CHARS")
    )
    # Turn-scoped concept-region collector (services/orion-recall/app/collectors/
    # concept_region.py) -- cheap, self-gating label-substring match against the
    # substrate concept graph (golden Orion/Juniper/Claude/relationship concepts +
    # organically-grown topic-foundry concepts, see orion/substrate/seed.py and
    # orion/substrate/adapters/topic_foundry.py). Reads via
    # app/substrate_store.py's lazily-initialized store handle (env-driven
    # backend selection: SUBSTRATE_STORE_BACKEND/FALKORDB_URI/
    # FALKORDB_SUBSTRATE_GRAPH below), never raises.
    RECALL_CONCEPT_REGION_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_CONCEPT_REGION_ENABLED")
    )
    RECALL_BELIEF_RENDER_BUDGET: int = Field(
        default=128, validation_alias=AliasChoices("RECALL_BELIEF_RENDER_BUDGET")
    )
    # Self-ledger recall (app/self_ledger.py, issue #4546). The partition allowlist is the
    # gate; these keys name the directory and the per-turn line cap. Read-only.
    RECALL_SELF_LEDGER_DIR: str = Field(
        default="/mnt/orion-fcc/self", validation_alias=AliasChoices("RECALL_SELF_LEDGER_DIR")
    )
    RECALL_SELF_LEDGER_MAX_LINES: int = Field(
        default=3, validation_alias=AliasChoices("RECALL_SELF_LEDGER_MAX_LINES")
    )
    # Lived-memory recall (app/lived_memory.py, issue #3533): episode_memory, stance
    # crystallizations and person facts, found by meaning + exact words, reranked by a local
    # cross-encoder, at most RECALL_LIVED_MEMORY_MAX_LINES lines into the chat prompt's
    # DURABLE MEMORY on the PCR continuity phase. Nothing below RECALL_LIVED_MEMORY_MIN_FIT
    # (reranker fit, tuned by evals/run_lived_memory_replay_eval.py) is injected.
    RECALL_LIVED_MEMORY_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_ENABLED")
    )
    RECALL_LIVED_MEMORY_CHROMA_URL: str = Field(
        default="http://orion-athena-vector-db:8000", validation_alias=AliasChoices("RECALL_LIVED_MEMORY_CHROMA_URL")
    )
    RECALL_LIVED_MEMORY_EMBED_URL: str = Field(
        default="http://orion-athena-vector-host:8320/embedding",
        validation_alias=AliasChoices("RECALL_LIVED_MEMORY_EMBED_URL"),
    )
    RECALL_LIVED_MEMORY_RERANK_URL: str = Field(
        default="http://orion-athena-vector-host:8320/rerank",
        validation_alias=AliasChoices("RECALL_LIVED_MEMORY_RERANK_URL"),
    )
    RECALL_LIVED_MEMORY_COLLECTION: str = Field(
        default="orion_lived_memory", validation_alias=AliasChoices("RECALL_LIVED_MEMORY_COLLECTION")
    )
    RECALL_LIVED_MEMORY_MIN_FIT: float = Field(
        default=0.004, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_MIN_FIT")
    )
    RECALL_LIVED_MEMORY_MIN_QUERY_TOKENS: int = Field(
        default=5, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_MIN_QUERY_TOKENS")
    )
    # Issue #3613: a message under the floor still searches when it names a known entity or the
    # short-message rewrite says a reply needs a memory. false = the plain floor (rollback switch).
    RECALL_LIVED_MEMORY_SHORT_GATE_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_SHORT_GATE_ENABLED")
    )
    RECALL_LIVED_MEMORY_MAX_LINES: int = Field(
        default=4, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_MAX_LINES")
    )
    RECALL_LIVED_MEMORY_TIMEOUT_SEC: float = Field(
        default=5.5, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_TIMEOUT_SEC")
    )
    # Step 2 (issue #3534). Pre-turn query rewrite on the LLM gateway's fast lane (route
    # RECALL_LIVED_MEMORY_REWRITE_ROUTE, never metacog, never an outside API): up to 3 short
    # searches from the message and the last turns of the conversation. Past
    # RECALL_LIVED_MEMORY_REWRITE_TIMEOUT_SEC the raw message is searched alone.
    RECALL_LIVED_MEMORY_REWRITE_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_REWRITE_ENABLED")
    )
    RECALL_LIVED_MEMORY_REWRITE_ROUTE: str = Field(
        default="quick_turn", validation_alias=AliasChoices("RECALL_LIVED_MEMORY_REWRITE_ROUTE")
    )
    RECALL_LIVED_MEMORY_REWRITE_TIMEOUT_SEC: float = Field(
        default=2.5, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_REWRITE_TIMEOUT_SEC")
    )
    # Link-following over episode_memory_referent: how many neighbours join the rerank (0 = off).
    RECALL_LIVED_MEMORY_LINK_TOP_K: int = Field(
        default=2, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_LINK_TOP_K")
    )
    # Issue #3674: read time words ("last week", "in October", a date) into a window and favour
    # memories from it; past-tense questions also get facts an update retired since (true then).
    # false = recall ignores time words. The zone resolves "yesterday" and "in October".
    RECALL_LIVED_MEMORY_TIME_WINDOW_ENABLED: bool = Field(
        default=True, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_TIME_WINDOW_ENABLED")
    )
    RECALL_LIVED_MEMORY_TIMEZONE: str = Field(
        default="America/Denver", validation_alias=AliasChoices("RECALL_LIVED_MEMORY_TIMEZONE")
    )
    # Living memory (app/lived_marks.py): off = marks are recorded in the trace and change no order.
    RECALL_LIVED_MEMORY_MARKS_STEER: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_MARKS_STEER")
    )
    # Recall by thread (app/lived_threads.py): after the memories, at most 2 subjects Orion followed before, in at most 900 characters,
    # with their dates, what is owed and any doubt. Off with RECALL_LIVED_MEMORY_ENABLED=false too.
    # Off until Juniper has read the three real days, the keeper and the leak guard are live, and the first night was run by hand.
    RECALL_CHAT_THREADS_ENABLED: bool = Field(default=False, validation_alias=AliasChoices("RECALL_CHAT_THREADS_ENABLED"))
    # The reranker's bar for a thread. It starts at the bar of the memories, and no replay has tuned it for threads yet.
    RECALL_CHAT_THREADS_MIN_FIT: float = Field(default=0.004, validation_alias=AliasChoices("RECALL_CHAT_THREADS_MIN_FIT"))
    # The LLM gateway's bus intake (the rewrite's RPC). Must match orion-llm-gateway's own.
    CHANNEL_LLM_INTAKE: str = Field(
        default="orion:exec:request:LLMGatewayService", validation_alias=AliasChoices("CHANNEL_LLM_INTAKE")
    )
    RECALL_LIVED_MEMORY_INDEX_INTERVAL_SEC: float = Field(
        default=300.0, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_INDEX_INTERVAL_SEC")
    )
    RECALL_LIVED_MEMORY_INDEX_BATCH: int = Field(
        default=25, validation_alias=AliasChoices("RECALL_LIVED_MEMORY_INDEX_BATCH")
    )
    # Phase 4 of the recall RDF->Falkor cutover (docs/superpowers/specs/
    # 2026-07-17-recall-rdf-writer-falkor-cutover-phase2-spec.md). When true,
    # storage/falkor_chat_adapter.py::fetch_falkor_chatturn_fragments SWAPS IN
    # for storage/rdf_adapter.py::fetch_rdf_chatturn_fragments in worker.py's
    # _query_backends -- not additive like the retired RECALL_GRAPHITI_IN_CHAT (that flag
    # merges an extra rail; this one replaces a rail, since the whole point of
    # this migration arc is retiring RDF/Fuseki). Independent of
    # RECALL_ENABLE_RDF/_rdf_enabled() -- Falkor chatturn fetch does not
    # require "RDF" to be enabled as a concept. Only covers chatturn fragments
    # (prompt/response text, joined from Postgres since the Falkor ChatTurn
    # node is deliberately thin). The Claim-based "graphtri" recall path
    # (formerly on Fuseki) was retired entirely -- a live audit found it
    # never carried real typed-claim data; superseded by the entity-
    # relatedness fusion-weight boost below. Code-level default stays
    # False (a safe fallback for any environment that hasn't set this key
    # at all -- False just means "keep using RDF for chatturn," not a
    # data-loss state, unlike RECALL_FALKOR_TAG_ENTITY_ENABLED's write-side
    # flag). The real operator default is True as of 2026-07-18 --
    # .env_example ships true; see its comment and README.md's "Known gap"
    # note for the historical-backfill caveat.
    RECALL_FALKOR_IN_CHAT: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_FALKOR_IN_CHAT")
    )
    # Last live Fuseki read path in this service: storage/rdf_adapter.py's
    # fetch_rdf_fragments (_fetch_rdf_neighborhood_fragments), a generic
    # keyword-vs-any-triple SPARQL scan. Confirmed live (2026-07-22, direct
    # Fuseki container log read) that it still fires on real recall calls --
    # not dead code the way graphtri turned out to be. When true,
    # storage/falkor_neighborhood_adapter.py::fetch_falkor_neighborhood_fragments
    # SWAPS IN for it -- matches real, canonical :Entity nodes and walks
    # MENTIONS_ENTITY to ChatTurns, rather than scanning arbitrary triples.
    # Scope is deliberately narrower in two ways, both disclosed in the new
    # module's docstring: (1) only real entity-name matches, not any keyword
    # substring anywhere in the store; (2) chat.history ChatTurns only, not
    # social-room or enrichment content (those never had a Falkor writer
    # this specific fetch could join against). Ships dark (False) until
    # live-verified against real orion_recall data and flipped, same rollout
    # shape as RECALL_FALKOR_IN_CHAT.
    RECALL_FALKOR_NEIGHBORHOOD_IN_CHAT: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_FALKOR_NEIGHBORHOOD_IN_CHAT")
    )
    # Idea 4 of docs/superpowers/specs/2026-07-24-bus-vitality-field-signal-brainstorm.md's
    # Phase 3+ arc (design doc: docs/superpowers/specs/2026-07-24-bus-synaptic-graph-
    # reasoning-consumer-design.md). When true, storage/falkor_bus_synaptic_adapter.py
    # ::fetch_bus_synaptic_anomaly_fragments() runs on every recall call (recall
    # runs on effectively every chat turn), reusing the exact anomaly Cypher
    # already live-verified in services/orion-hub/scripts/bus_synaptic_graph_routes.py.
    # Fixed, parameterized queries only -- never free-form Cypher. Unconditional,
    # not query_text-gated (unlike RECALL_FALKOR_NEIGHBORHOOD_IN_CHAT above):
    # self-awareness of transport-layer stress isn't naturally "about" what the
    # user said. Returns [] (not a "nothing found" fragment) on the common case
    # where nothing is anomalous -- ships dark until live-verified.
    RECALL_BUS_SYNAPTIC_ANOMALY_IN_CHAT: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_BUS_SYNAPTIC_ANOMALY_IN_CHAT")
    )
    # Recency floor for fetch_bus_synaptic_anomaly_fragments(): exclude Falkor
    # PUBLISHES/CAUSALLY_FOLLOWED_BY edges whose last_seen_epoch is older than
    # this window. Without it, frozen gap_zscore on long-dead channels (e.g.
    # orion:dream:log) reach unified-turn recall and read as live bus activity.
    RECALL_BUS_SYNAPTIC_ANOMALY_MAX_AGE_SEC: float = Field(
        default=86400.0,
        validation_alias=AliasChoices("RECALL_BUS_SYNAPTIC_ANOMALY_MAX_AGE_SEC"),
    )
    # Phase 2 of the entity-graph-reasoning arc (docs/superpowers/specs/
    # 2026-07-19-recall-entity-graph-reasoning-arc.md): fuse_candidates
    # (fusion.py) additively boosts a candidate's composite score when its
    # source turn's MENTIONS_ENTITY set overlaps with entities Jaccard-
    # related to the query's own extracted entities (app/storage/
    # falkor_entity_relatedness.py::fetch_related_entities). Ships dark --
    # the chosen integration shape (fusion-weight boost, over query-
    # expansion or a new backend) directly couples relatedness scoring into
    # an already-complex ranking function, so it needs live before/after
    # evidence before flipping on, same bar as every other Falkor swap-in
    # in this service. Scoped to falkor_chat candidates only in this first
    # cut: that's the only source whose id/uri reliably IS the real Falkor
    # turn_id (confirmed by reading falkor_chat_adapter.py) -- sql_chat's id
    # is a correlation_id/synthetic fallback that doesn't always match.
    #
    # FIXED (was a known limitation): app/worker.py::_extract_entities had a
    # literal double-backslash regex bug (`\\s`/`\\.` inside an r-string
    # match a literal backslash, not whitespace/dot) that silently broke
    # multi-word entity spans ("New York" -> "New","York" separately) and
    # dropped all-caps acronyms ("NVIDIA" -> nothing). Fixed in its own
    # changeset (worker.py::_extract_entities' docstring, and
    # tests/test_extract_entities.py) after confirming, by reading every
    # caller, that the fix only improves the other two call sites too (more
    # precise SQL ILIKE patterns, better query-expansion signals) -- not
    # something this boost feature should have carried a caveat about
    # forever. Still no stopword filtering (sentence-initial capitalized
    # words like "Tell" still extract as false-positive "entities") -- a
    # separate, smaller, still-open precision gap, not a correctness bug.
    #
    # SECOND FIX, load-bearing: live testing across 6 real queries / 3
    # profiles showed the boost-only design above NEVER changed a single
    # ranking, because falkor_chat's own fetch (falkor_chat_adapter.py) is
    # deliberately recency-windowed with no query filter (Phase 4's own
    # design) -- an entity from an older turn never entered the candidate
    # pool for the boost to act on in the first place. _compute_entity_
    # relatedness_boost_map now ALSO fetches real ChatTurn ids that mention
    # the query's target entities directly (fetch_turns_mentioning_entities,
    # independent of recency), hydrates them via the same Postgres join
    # falkor_chat_adapter.py already uses, and injects them as new
    # candidates -- not just re-ranking whatever the recency fetch happened
    # to grab. This is what actually made the feature work: re-verified
    # live afterward, 4 of 6 real queries changed, and in every changed case
    # the new top result was visibly more relevant to the query's topic
    # (e.g. "Tesla gpu setup" surfaced a real GPU-status turn instead of an
    # unrelated recent one); both no-entity control queries stayed
    # unchanged, confirming no false-positive regression. Re-runnable via
    # scripts/live_verify_entity_relatedness_boost.py.
    #
    # Flipped live 2026-07-19 on the strength of that evidence. Known,
    # disclosed, unproven-live gap: injected candidates don't pass through
    # _suppress_self_hits (which runs before injection in process_recall)
    # -- low risk in practice since entity extraction from a turn is async/
    # post-persist, so the current turn's own entities are not normally in
    # Falkor yet when recall runs for that same turn, but not proven
    # impossible. Worth a follow-up test, not treated as blocking.
    #
    # THIRD FIX, same day, found from real live usage (not synthetic test
    # queries): a mundane message that simply addresses the assistant by
    # name ("Orion, what do you think about the deploy?") extracted "orion"
    # as a query entity and scored it a flat 1.0 -- "orion"/"juniper" are
    # the two most frequent nodes in the WHOLE graph (282/260 mentions,
    # confirmed live), so this injected generic filler turns ("thanks,
    # appreciated.", "word, good advice") at full boost strength purely
    # because they happened to mention Orion/Juniper by name. Two-part fix:
    # (a) fetch_entity_degrees applies an IDF-style discount (K/degree) to
    # EVERY target entity's score, direct-matched or Jaccard-related alike
    # -- Jaccard-related scores already had partial frequency awareness via
    # their own degree2 denominator, the direct-match path had none.
    # (b) Discounting the SCORE alone was live-confirmed insufficient: an
    # injected candidate still carries the same fixed base_score as a
    # genuinely recency-fetched one, so a heavily-discounted-but-nonzero
    # boost still let a "thanks, appreciated." turn place top-4. Entities
    # whose discounted score falls below _ENTITY_RELATEDNESS_MIN_INJECTION_
    # SCORE can still weakly BOOST an already-present candidate, but can no
    # longer single-handedly pull a new turn INTO the pool. Re-verified
    # live: "Orion, what do you think..." now correctly falls back to plain
    # recency (no entity signal strong enough to act on -- the honest
    # pre-Phase-2 baseline) instead of injecting 6 generic turns; "Tesla gpu
    # setup"/"Atlas" (genuinely specific entities) are unaffected and still
    # surface real, relevant content.
    RECALL_ENTITY_RELATEDNESS_BOOST_ENABLED: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_ENTITY_RELATEDNESS_BOOST_ENABLED")
    )

    # ── RDF / GraphDB (recall-specific) ───────────────────────────────
    RECALL_RDF_ENDPOINT_URL: Optional[str] = Field(default=None, validation_alias=AliasChoices("RECALL_RDF_ENDPOINT_URL"))
    RECALL_RDF_QUERY_URL: Optional[str] = Field(default=None, validation_alias=AliasChoices("RECALL_RDF_QUERY_URL"))
    RECALL_RDF_TIMEOUT_SEC: float = Field(default=5.0, validation_alias=AliasChoices("RECALL_RDF_TIMEOUT_SEC"))
    RECALL_RDF_USER: str = Field(default="admin", validation_alias=AliasChoices("RECALL_RDF_USER", "GRAPHDB_USER"))
    RECALL_RDF_PASS: str = Field(default="admin", validation_alias=AliasChoices("RECALL_RDF_PASS", "GRAPHDB_PASS"))
    RECALL_RDF_ENABLE_SUMMARIES: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_RDF_ENABLE_SUMMARIES")
    )

    # ── Bounded retrieval (2026-09-29 design, Phase 1) ─────────────────
    # docs/superpowers/specs/2026-09-29-recall-retrieval-query-architecture-design.md.
    # Intake: a fragment longer than this (and no caller retrieval_query) is
    # deterministically condensed to at most this many characters before any
    # expansion. <= 0 disables condensation (searches the fragment as-is).
    RECALL_MAX_QUERY_CHARS: int = Field(default=600, validation_alias=AliasChoices("RECALL_MAX_QUERY_CHARS"))
    # At most this many extracted entities become sub-queries (stopword-
    # filtered, specificity-ranked). 0 = uncapped and unfiltered: every
    # extracted entity becomes a sub-query and a related_by_entities pattern,
    # in first-appearance order (the pre-2026-09-29 entity fan-out). It does
    # NOT restore the rest of the old pipeline: feeds still run once, fetches
    # stay concurrent under the deadline, condensation is RECALL_MAX_QUERY_CHARS,
    # the deadline is RECALL_DEADLINE_MS_DEFAULT, browse is
    # RECALL_BROWSE_SHORTCUT_ENABLED, and the regex/window fixes stay. Read
    # with an explicit `is None` check, never `x or DEFAULT`, so 0 survives.
    RECALL_MAX_SUB_QUERIES: int = Field(default=4, ge=0, validation_alias=AliasChoices("RECALL_MAX_SUB_QUERIES"))
    # Overall fetch deadline when the caller sends no deadline_ms (caller
    # deadline_ms wins, at 80%). Below the 90s caller RPC timeout so recall
    # answers with what it has instead of timing out. <= 0 disables.
    RECALL_DEADLINE_MS_DEFAULT: int = Field(default=60000, validation_alias=AliasChoices("RECALL_DEADLINE_MS_DEFAULT"))
    # Max backend units (incl. the anchor rail) in flight per recall. Several
    # open their own Postgres connection, so this is also the per-recall
    # connection ceiling for the fetch stage.
    RECALL_FETCH_CONCURRENCY: int = Field(default=4, ge=1, validation_alias=AliasChoices("RECALL_FETCH_CONCURRENCY"))
    # Recent-only "show recent memories" shortcut (skips retrieval). Off by
    # default: it was dead code on main until 2026-09-29, and when on it
    # still only fires for short text whose object is memory/memories.
    RECALL_BROWSE_SHORTCUT_ENABLED: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_BROWSE_SHORTCUT_ENABLED")
    )

    # ── SQL timeline knobs ────────────────────────────────────────────
    RECALL_ENABLE_SQL_TIMELINE: bool = Field(default=True, validation_alias=AliasChoices("RECALL_ENABLE_SQL_TIMELINE"))
    RECALL_SQL_SINCE_MINUTES: int = Field(default=180, validation_alias=AliasChoices("RECALL_SQL_SINCE_MINUTES"))
    RECALL_SQL_TOP_K: int = Field(default=10, validation_alias=AliasChoices("RECALL_SQL_TOP_K"))
    # Default timeline source is chat history. When RECALL_SQL_TIMELINE_TABLE == RECALL_SQL_CHAT_TABLE,
    # sql_timeline uses RECALL_SQL_CHAT_* columns to build "User/Orion" turns and ignores TIMELINE_* columns.
    # When RECALL_SQL_TIMELINE_TABLE is another table (e.g. collapse_mirror), TIMELINE_* columns are used.
    RECALL_SQL_TIMELINE_TABLE: str = Field(default="chat_history_log", validation_alias=AliasChoices("RECALL_SQL_TIMELINE_TABLE"))
    RECALL_SQL_TIMELINE_TS_COL: str = Field(default="timestamp", validation_alias=AliasChoices("RECALL_SQL_TIMELINE_TS_COL"))
    RECALL_SQL_TIMELINE_TEXT_COL: str = Field(default="summary", validation_alias=AliasChoices("RECALL_SQL_TIMELINE_TEXT_COL"))
    RECALL_SQL_TIMELINE_SESSION_COL: str = Field(default="observer", validation_alias=AliasChoices("RECALL_SQL_TIMELINE_SESSION_COL"))
    RECALL_SQL_TIMELINE_NODE_COL: str = Field(default="observer_state", validation_alias=AliasChoices("RECALL_SQL_TIMELINE_NODE_COL"))
    RECALL_SQL_TIMELINE_TAGS_COL: str = Field(default="tags", validation_alias=AliasChoices("RECALL_SQL_TIMELINE_TAGS_COL"))
    # Juniper observer filter is intended for collapse_mirror timelines only.
    RECALL_SQL_TIMELINE_REQUIRE_JUNIPER_OBSERVER: Optional[bool] = Field(
        default=None, validation_alias=AliasChoices("RECALL_SQL_TIMELINE_REQUIRE_JUNIPER_OBSERVER")
    )

    # ── SQL message table (optional) ──────────────────────────────────
    RECALL_SQL_MESSAGE_TABLE: str = Field(default="", validation_alias=AliasChoices("RECALL_SQL_MESSAGE_TABLE"))
    RECALL_SQL_MESSAGE_ROLE_COL: str = Field(
        default="role", validation_alias=AliasChoices("RECALL_SQL_MESSAGE_ROLE_COL")
    )
    RECALL_SQL_MESSAGE_TEXT_COL: str = Field(
        default="text", validation_alias=AliasChoices("RECALL_SQL_MESSAGE_TEXT_COL")
    )
    RECALL_SQL_MESSAGE_CREATED_AT_COL: str = Field(
        default="created_at", validation_alias=AliasChoices("RECALL_SQL_MESSAGE_CREATED_AT_COL")
    )

    # ── Future tensor / ranker toggles ────────────────────────────────
    RECALL_TENSOR_RANKER_ENABLED: bool = Field(default=False, validation_alias=AliasChoices("RECALL_TENSOR_RANKER_ENABLED"))
    RECALL_TENSOR_RANKER_MODEL_PATH: str = Field(
        default="/mnt/storage-warm/orion/recall/tensor-ranker.pt",
        validation_alias=AliasChoices("RECALL_TENSOR_RANKER_MODEL_PATH"),
    )

    # ── Graph Compression backend ─────────────────────────────────────
    RECALL_COMPRESSION_ENABLED: bool = Field(
        default=False, validation_alias=AliasChoices("RECALL_COMPRESSION_ENABLED")
    )
    RECALL_COMPRESSION_PG_DSN: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("RECALL_COMPRESSION_PG_DSN")
    )
    RECALL_COMPRESSION_RDF_QUERY_URL: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("RECALL_COMPRESSION_RDF_QUERY_URL")
    )
    RECALL_COMPRESSION_RDF_USER: str = Field(
        default="admin", validation_alias=AliasChoices("RECALL_COMPRESSION_RDF_USER")
    )
    RECALL_COMPRESSION_RDF_PASS: str = Field(
        default="orion", validation_alias=AliasChoices("RECALL_COMPRESSION_RDF_PASS")
    )
    RECALL_COMPRESSION_TIMEOUT_SEC: float = Field(
        default=3.0, validation_alias=AliasChoices("RECALL_COMPRESSION_TIMEOUT_SEC")
    )

    # ── Helpers ───────────────────────────────────────────────────────
    @field_validator(
        "RECALL_VECTOR_BASE_URL",
        "RECALL_VECTOR_EMBEDDING_URL",
        "RECALL_RDF_ENDPOINT_URL",
        "RECALL_RDF_QUERY_URL",
        "RECALL_COMPRESSION_PG_DSN",
        "RECALL_COMPRESSION_RDF_QUERY_URL",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, v):
        if v is None:
            return None
        if isinstance(v, str) and v.strip() == "":
            return None
        return v

    @model_validator(mode="after")
    def _derive_endpoints(self):
        # If recall-specific base URL is not set, build from VECTOR_DB_HOST/PORT
        if not self.RECALL_VECTOR_BASE_URL:
            self.RECALL_VECTOR_BASE_URL = f"http://{self.VECTOR_DB_HOST}:{self.VECTOR_DB_PORT}"

        # Default Juniper filter only for collapse_mirror timelines.
        if self.RECALL_SQL_TIMELINE_REQUIRE_JUNIPER_OBSERVER is None:
            self.RECALL_SQL_TIMELINE_REQUIRE_JUNIPER_OBSERVER = (
                self.RECALL_SQL_TIMELINE_TABLE == "collapse_mirror"
            )

        if not self.RECALL_RDF_ENDPOINT_URL and self.RECALL_RDF_QUERY_URL:
            self.RECALL_RDF_ENDPOINT_URL = str(self.RECALL_RDF_QUERY_URL).strip()

        # RDF query endpoint: explicit recall URL, RECALL_RDF_QUERY_URL, RDF_STORE_QUERY_URL, or legacy GraphDB
        # only when GRAPH_BACKEND=graphdb (never implicit GraphDB from GRAPHDB_URL alone).
        if not self.RECALL_RDF_ENDPOINT_URL:
            q = (self.RECALL_RDF_QUERY_URL or "").strip()
            if not q:
                q = (os.getenv("RDF_STORE_QUERY_URL") or "").strip()
            if q:
                self.RECALL_RDF_ENDPOINT_URL = q
            elif (os.getenv("GRAPH_BACKEND") or "").strip().lower() == "graphdb" and (self.GRAPHDB_URL or "").strip():
                base = self.GRAPHDB_URL.rstrip("/")
                self.RECALL_RDF_ENDPOINT_URL = f"{base}/repositories/{self.GRAPHDB_REPO}"

        return self


settings = Settings()
