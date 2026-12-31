from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings

from .profiles import LLMProfile, LLMProfileRegistry


class Settings(BaseSettings):
    # Service identity
    service_name: str = Field("llm-gateway", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: Optional[str] = Field(None, alias="NODE_NAME")

    # Bus config
    orion_bus_url: str = Field("redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    orion_bus_enforce_catalog: bool = Field(False, alias="ORION_BUS_ENFORCE_CATALOG")
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")

    # Intake from other services
    channel_llm_intake: str = Field("orion:exec:request:LLMGatewayService", alias="CHANNEL_LLM_INTAKE")
    channel_vector_latent_upsert: str = Field(
        "orion:vector:latent:upsert",
        alias="CHANNEL_VECTOR_LATENT_UPSERT",
    )
    channel_embedding_generate: str = Field(
        "orion:embedding:generate",
        alias="CHANNEL_EMBEDDING_GENERATE",
    )

    # Spark
    channel_spark_introspect_candidate: str = Field(
        "orion:spark:introspect:candidate",
        alias="CHANNEL_SPARK_INTROSPECT_CANDIDATE",
    )

    # Backend routing defaults
    default_backend: str = Field("vllm", alias="ORION_LLM_DEFAULT_BACKEND")
    default_model: str = Field("Active-GGUF-Model", alias="ORION_DEFAULT_LLM_MODEL")

    # Backend endpoints. There are no LLM URLs here any more: every chat call is placed by
    # orion-gpu-pool (app/pool_placement.py) and sent to the URL of the granted role.
    ollama_use_openai_compat: bool = Field(False, alias="ORION_LLM_OLLAMA_USE_OPENAI")
    orion_vector_host_url: Optional[str] = Field(
        "http://orion-athena-vector-host:8320",
        alias="ORION_VECTOR_HOST_URL",
    )

    # If false, the gateway will NOT attempt a secondary embedding call.
    # If true, and the backend response did not already include an embedding/vector,
    # the gateway will try to fetch one from the embedding URLs (cola/llamacpp/vllm/ollama).
    include_embeddings: bool = Field(False, alias="ORION_LLM_INCLUDE_EMBEDDINGS")

    # Vector collections
    orion_vector_latent_collection: str = Field(
        "orion_latent_store",
        alias="ORION_VECTOR_LATENT_COLLECTION",
    )

    # Timeout knobs (shared across backends)
    connect_timeout_sec: float = Field(10.0, alias="CONNECT_TIMEOUT_SEC")
    read_timeout_sec: float = Field(60.0, alias="READ_TIMEOUT_SEC")
    llm_logprob_summary_enabled: bool = Field(False, alias="LLM_LOGPROB_SUMMARY_ENABLED")
    llm_logprob_top_k_default: int = Field(5, alias="LLM_LOGPROB_TOP_K_DEFAULT")
    llm_logprob_low_margin_threshold: float = Field(0.5, alias="LLM_LOGPROB_LOW_MARGIN_THRESHOLD")
    llm_logprob_low_logprob_threshold: float = Field(-2.0, alias="LLM_LOGPROB_LOW_LOGPROB_THRESHOLD")
    llm_logprob_unstable_span_min_len: int = Field(3, alias="LLM_LOGPROB_UNSTABLE_SPAN_MIN_LEN")
    llm_logprob_native_completion_enabled: bool = Field(
        False, alias="LLM_LOGPROB_NATIVE_COMPLETION_ENABLED"
    )
    llm_logprob_native_completion_max_tokens: int = Field(
        256, alias="LLM_LOGPROB_NATIVE_COMPLETION_MAX_TOKENS"
    )

    # Profiles config
    llm_profiles_config_path: Optional[Path] = Field(None, alias="LLM_PROFILES_CONFIG_PATH")
    llm_default_profile_name: Optional[str] = Field(None, alias="LLM_DEFAULT_PROFILE_NAME")

    # Placement: config/gpu_pool.yaml `routes:` maps a route name to a pool work class and
    # priority; the pool grants the role (url, served_by, ctx). A route not listed is refused.
    gpu_pool_config_path: str = Field("/app/config/gpu_pool.yaml", alias="GPU_POOL_CONFIG_PATH")
    # How long a call may wait in the pool's queue for a grant (never longer than the caller's own
    # gateway_read_timeout_sec). Background-priority routes may wait longer.
    llm_gateway_pool_wait_sec: float = Field(300.0, gt=0, alias="LLM_GATEWAY_POOL_WAIT_SEC")
    llm_gateway_pool_background_wait_sec: float = Field(
        900.0, gt=0, alias="LLM_GATEWAY_POOL_BACKGROUND_WAIT_SEC"
    )
    # HTTP passthroughs (OpenAI/Anthropic) hold a client socket open while queued: their pool wait
    # is this, never the bus budgets above. The queued acquire is withdrawn if the client leaves.
    llm_gateway_pool_passthrough_wait_sec: float = Field(
        60.0, gt=0, alias="LLM_GATEWAY_POOL_PASSTHROUGH_WAIT_SEC"
    )
    # Threads per granted role URL (one executor per role, never one shared across lanes).
    llm_gateway_executor_workers_per_role: int = Field(
        8, ge=1, le=128, alias="LLM_GATEWAY_EXECUTOR_WORKERS_PER_ROLE"
    )
    # `quick`, not `chat`: a request that names no route must never land on Juniper's reserved
    # Hub lane (live .env has said quick since 2026-08; the code default lagged behind it).
    llm_route_default: str = Field("quick", alias="LLM_ROUTE_DEFAULT")

    llm_lane_default: str = Field("chat", alias="LLM_LANE_DEFAULT")
    llm_lane_routing_enabled: bool = Field(True, alias="LLM_LANE_ROUTING_ENABLED")
    llm_gateway_health_port: int = Field(8210, alias="LLM_GATEWAY_HEALTH_PORT")
    llm_gateway_concurrent_handlers: bool = Field(True, alias="LLM_GATEWAY_CONCURRENT_HANDLERS")
    # Inference grammar windows (services/orion-llm-gateway/app/grammar_emit.py): the
    # gateway counts its own bus-RPC call outcomes per serving node and publishes one
    # grammar trace per window on orion:grammar:event. Off by default: turning it on
    # adds ~2-4 grammar_events rows per window and nothing else until the substrate
    # reducer (ENABLE_LLM_INFERENCE_REDUCER) and field flag are also on.
    llm_gateway_grammar_enabled: bool = Field(False, alias="LLM_GATEWAY_GRAMMAR_ENABLED")
    llm_gateway_grammar_window_sec: float = Field(60.0, alias="LLM_GATEWAY_GRAMMAR_WINDOW_SEC")
    # Per-call token ledger (app/call_usage_emit.py): one llm.call.usage.v1 per call that reached a
    # model (bus RPC and HTTP passthroughs), with its correlation id, on orion:llm:call:usage ->
    # sql-writer llm_call_usage. Counts and clocks only, no text. Independent of the grammar flag.
    llm_gateway_call_usage_enabled: bool = Field(True, alias="LLM_GATEWAY_CALL_USAGE_ENABLED")

    llm_gateway_anthropic_passthrough_enabled: bool = Field(
        True, alias="LLM_GATEWAY_ANTHROPIC_PASSTHROUGH_ENABLED"
    )
    llm_gateway_anthropic_passthrough_timeout_sec: float = Field(
        900.0, alias="LLM_GATEWAY_ANTHROPIC_PASSTHROUGH_TIMEOUT_SEC"
    )
    llm_gateway_openai_passthrough_enabled: bool = Field(
        True, alias="LLM_GATEWAY_OPENAI_PASSTHROUGH_ENABLED"
    )
    atlas_metacog_profile_name: Optional[str] = Field(None, alias="ATLAS_METACOG_PROFILE_NAME")

    # Default structured-output method when options.structured_output_method is auto/unset
    llm_structured_output_method: str = Field(
        default="none",
        alias="LLM_STRUCTURED_OUTPUT_METHOD",
        description=(
            "Gateway default for llama.cpp response_format builder: json_object_schema, "
            "json_schema_schema, json_object_only, none, or auto."
        ),
    )
    # Rollback kill switch for exact single-missing-closing-brace repair on completed Strata JSON replies (issue #5560).
    llm_gateway_strata_missing_brace_repair_enabled: bool = Field(
        default=True,
        alias="LLM_GATEWAY_STRATA_MISSING_BRACE_REPAIR_ENABLED",
        description=(
            "When true, repair a single missing final root '}' on completed (finish_reason=stop) Strata JSON replies. "
            "Set false as an immediate env rollback without rebuilding the image."
        ),
    )

    # --- Vision / chat attachments ---
    # Capability is read from the worker's own /props, never from the profile
    # registry's supports_vision claim -- see app/vision.py for why.
    llm_gateway_vision_enabled: bool = Field(
        default=True,
        alias="LLM_GATEWAY_VISION_ENABLED",
        description="Master switch. When false, every route is treated as blind and images are refused.",
    )
    llm_gateway_vision_props_cache_ttl_sec: float = Field(
        default=300.0,
        alias="LLM_GATEWAY_VISION_PROPS_CACHE_TTL_SEC",
        description="How long a worker's /props modality report is trusted before re-probing.",
    )
    llm_gateway_vision_props_timeout_sec: float = Field(
        default=5.0,
        alias="LLM_GATEWAY_VISION_PROPS_TIMEOUT_SEC",
    )
    llm_gateway_attachment_base_url: str = Field(
        default="",
        alias="LLM_GATEWAY_ATTACHMENT_BASE_URL",
        description=(
            "Trusted base the gateway builds attachment fetch URLs from, as "
            "'<base>/<sha256>'. The ref's own source_url is client-controlled and is "
            "deliberately NOT used. Empty means refuse to fetch attachments at all."
        ),
    )
    llm_gateway_percept_base_url: str = Field(
        default="",
        alias="LLM_GATEWAY_PERCEPT_BASE_URL",
        description=(
            "Trusted base for attachments with kind='percept' -- camera frames, "
            "served by orion-percept-store. Separate from the chat attachment base "
            "on purpose: percepts are frames of a private home with their own short "
            "retention, and the chat store is served by Hub, which also holds the "
            "docker socket. Empty means refuse to fetch percepts; it must NOT fall "
            "back to the chat base."
        ),
    )
    llm_gateway_attachment_allowed_hosts: str = Field(
        default="",
        alias="LLM_GATEWAY_ATTACHMENT_ALLOWED_HOSTS",
        description=(
            "Comma-separated hostnames the derived fetch URL may resolve to. "
            "Defence in depth over the base URL above, not the primary control. "
            "Empty means refuse everything."
        ),
    )
    llm_gateway_attachment_max_bytes: int = Field(
        default=8_388_608,
        alias="LLM_GATEWAY_ATTACHMENT_MAX_BYTES",
    )
    llm_gateway_attachment_fetch_timeout_sec: float = Field(
        default=10.0,
        alias="LLM_GATEWAY_ATTACHMENT_FETCH_TIMEOUT_SEC",
    )

    class Config:
        env_file = ".env"
        extra = "ignore"

    @model_validator(mode='after')
    def enforce_no_embeddings(self) -> "Settings":
        if self.include_embeddings:
            self.include_embeddings = False
        return self

    def load_profile_registry(self) -> LLMProfileRegistry:
        if not self.llm_profiles_config_path:
            return LLMProfileRegistry(profiles={})

        try:
            with self.llm_profiles_config_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
        except FileNotFoundError:
            return LLMProfileRegistry(profiles={})

        profiles_dict = raw.get("profiles", {}) or {}
        parsed = {name: LLMProfile(name=name, **data) for name, data in profiles_dict.items()}
        return LLMProfileRegistry(profiles=parsed)


settings = Settings()
