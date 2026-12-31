from __future__ import annotations

import logging
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

logger = logging.getLogger("orion-harness-governor.settings")


class HarnessGovernorSettings(BaseSettings):
    service_name: str = Field("orion-harness-governor", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    port: int = Field(7156, alias="HARNESS_GOVERNOR_PORT")

    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    orion_bus_enforce_catalog: bool = Field(False, alias="ORION_BUS_ENFORCE_CATALOG")
    orion_bus_url: str = Field("redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")
    orion_harness_governor_enabled: bool = Field(True, alias="ORION_HARNESS_GOVERNOR_ENABLED")
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health). See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    # RPC-health snapshot publish (orion:rpc_health:snapshot) from the shared dispatch
    # bus: cortex-exec :background / substrate finalize RPCs plus the FCC motor's
    # subprocess wall time as hop fcc:<role> (bus_listener.fcc_hop_key). channel_latency needs
    # orion-signal-gateway + orion-equilibrium-service on a build that knows the field
    # (RpcHealthSnapshotV1 is extra="forbid") -- rebuild those first.
    rpc_health_publish_enabled: bool = Field(True, alias="RPC_HEALTH_PUBLISH_ENABLED")
    rpc_health_publish_interval_sec: float = Field(30.0, gt=0.0, alias="RPC_HEALTH_PUBLISH_INTERVAL_SEC")
    rpc_health_channel_latency_enabled: bool = Field(True, alias="RPC_HEALTH_CHANNEL_LATENCY_ENABLED")

    channel_harness_run_request: str = Field(
        "orion:harness:run:request",
        alias="CHANNEL_HARNESS_RUN_REQUEST",
    )
    # Agent compute lane's own request channel -- a second, independent
    # `run_bus_worker` loop subscribes here (see main.py's lifespan) so a long
    # agent-lane turn (curiosity, Mode=Agent+Compute=Agent) never sits behind
    # a chat-lane turn, or vice versa, in the same queue. Same handler code
    # (`_handle_bus_message` / `handle_harness_run_request`) either way --
    # only which channel feeds it differs. Must match Hub's
    # CHANNEL_HARNESS_RUN_REQUEST_AGENT exactly, same as the chat channel above.
    channel_harness_run_request_agent: str = Field(
        "orion:harness:run:request:agent",
        alias="CHANNEL_HARNESS_RUN_REQUEST_AGENT",
    )
    channel_harness_run_artifact: str = Field(
        "orion:harness:run:artifact",
        alias="CHANNEL_HARNESS_RUN_ARTIFACT",
    )
    channel_harness_result_prefix: str = Field(
        "orion:harness:run:result:",
        alias="CHANNEL_HARNESS_RESULT_PREFIX",
    )
    channel_grammar_event: str = Field(
        "orion:grammar:event",
        alias="CHANNEL_GRAMMAR_EVENT",
    )
    channel_cortex_exec_request: str = Field(
        "orion:cortex:exec:request:background",
        validation_alias=AliasChoices("CHANNEL_CORTEX_EXEC_REQUEST", "CORTEX_EXEC_REQUEST_CHANNEL"),
        alias="CHANNEL_CORTEX_EXEC_REQUEST",
    )
    channel_cortex_exec_result_prefix: str = Field(
        "orion:exec:result",
        validation_alias=AliasChoices("CHANNEL_CORTEX_EXEC_RESULT_PREFIX", "CORTEX_EXEC_RESULT_PREFIX"),
        alias="CHANNEL_CORTEX_EXEC_RESULT_PREFIX",
    )
    channel_finalize_appraisal_request: str = Field(
        "orion:substrate:finalize_appraisal:request",
        alias="CHANNEL_FINALIZE_APPRAISAL_REQUEST",
    )
    channel_finalize_appraisal_result_prefix: str = Field(
        "orion:substrate:finalize_appraisal:result:",
        alias="CHANNEL_FINALIZE_APPRAISAL_RESULT_PREFIX",
    )
    channel_post_turn_closure: str = Field(
        "orion:substrate:post_turn_closure",
        alias="CHANNEL_POST_TURN_CLOSURE",
    )
    channel_system_error: str = Field(
        "orion:system:error",
        validation_alias=AliasChoices("CHANNEL_SYSTEM_ERROR", "ORION_ERROR_CHANNEL"),
        alias="CHANNEL_SYSTEM_ERROR",
    )
    channel_harness_run_step: str = Field(
        "orion:harness:run:step",
        alias="CHANNEL_HARNESS_RUN_STEP",
    )
    channel_harness_run_cancel: str = Field(
        "orion:harness:run:cancel",
        alias="CHANNEL_HARNESS_RUN_CANCEL",
    )
    # Hub hands over a message Juniper sent while a turn runs (app/interject_listener.py).
    channel_harness_run_interject: str = Field(
        "orion:harness:run:interject",
        alias="CHANNEL_HARNESS_RUN_INTERJECT",
    )
    # A feeling that won Orion's attention reaches the run or chat they are in (app/feeling_offers.py). The motor's hook
    # (orion/fcc/feeling_hook.py) reads the same switch from the environment.
    feeling_noticed_enabled: bool = Field(True, alias="FEELING_NOTICED_ENABLED")
    # Never in chat in these hours. The same keys, and the same rule, as Hub's outreach (orion/quiet_hours.py).
    hub_endogenous_outreach_quiet_start_hour: int = Field(23, alias="HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR")
    hub_endogenous_outreach_quiet_end_hour: int = Field(8, alias="HUB_ENDOGENOUS_OUTREACH_QUIET_END_HOUR")
    hub_endogenous_outreach_tz: str = Field("America/Denver", alias="HUB_ENDOGENOUS_OUTREACH_TZ")
    # Draft-first display (spec L8): the grounded draft, published before the
    # finalize judge when the Hub asks (HarnessRunRequestV1.draft_preview).
    channel_harness_run_draft_preview: str = Field(
        "orion:harness:run:draft_preview",
        alias="CHANNEL_HARNESS_RUN_DRAFT_PREVIEW",
    )

    # orion-llm-gateway base URL, read directly from the environment by
    # orion.harness.fcc_motor.run_fcc_turn: a turn holding a GPU pool lease sends
    # its Anthropic-compatible calls straight to the gateway (ANTHROPIC_BASE_URL)
    # so the lease header is honoured. Mirrored here so operators see the
    # effective value. (GPU pool stage 6.3 removed its other use, the pre-turn
    # GET /routes read: the runner now reads pool state over the bus.)
    harness_llm_gateway_url: str = Field(
        "http://llm-gateway:8210", alias="HARNESS_LLM_GATEWAY_URL"
    )

    # 7200, matching .env_example and the compose default (raised from 2400 on
    # 2026-09-19 -- see .env_example's own comment for why). This code default
    # is only reached if the key is absent entirely (compose always passes it),
    # but a stale copy here is a fourth copy of a number that has already
    # drifted once before -- live was 1600 while this, .env_example and the
    # compose default all still said 900 on 2026-08-26. See
    # fcc_motor._build_subprocess_env: this value is stamped into the sandbox
    # so the turn itself can read its own deadline, which makes a wrong
    # default something Orion is told, not just something operators misread.
    fcc_timeout_sec: float = Field(7200.0, alias="HARNESS_FCC_TIMEOUT_SEC")
    # Cap on one stream-json line, read directly from the environment by
    # orion.harness.fcc_motor; mirrored here so operators see the effective
    # value. See fcc_motor._stream_stall_timeout_sec for why this exists
    # separately from fcc_timeout_sec (whole-turn budget). Raised 180 -> 420
    # on 2026-09-08 after every confirmed world-pulse-read Stage 2
    # empty_generation traced back to this exact stall firing on a
    # contended shared GPU -- see .env_example's comment for the full
    # rationale.
    harness_fcc_stream_stall_timeout_sec: float = Field(
        420.0, alias="HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC"
    )
    # Raised 180 -> 480 / 300 -> 540 (2026-09-15): live curiosity self-inquiry
    # finalize (corr 731f9aed / b106fbf1) needed 264-295s on the agent LLM for
    # ~50k-char prompts before cortex-exec published a result, while harness
    # abandoned at 180s (reflect) / 300s (repair). Verb YAML timeouts must stay
    # in lockstep -- see harness_finalize_reflect.yaml / orion_response_repair.yaml.
    finalize_reflect_timeout_sec: float = Field(480.0, alias="FINALIZE_REFLECT_TIMEOUT_SEC")
    response_repair_timeout_sec: float = Field(540.0, alias="RESPONSE_REPAIR_TIMEOUT_SEC")
    substrate_finalize_timeout_sec: float = Field(5.0, alias="SUBSTRATE_FINALIZE_TIMEOUT_SEC")
    finalize_quick_gate_epsilon: float = Field(0.08, alias="FINALIZE_QUICK_GATE_EPSILON")
    # Intention ledger D0; read at call time by orion/harness/promise_gate.py, mirrored
    # here so operators see the effective flag.
    orion_promise_ledger_enabled: bool = Field(True, alias="ORION_PROMISE_LEDGER_ENABLED")

    harness_fcc_mcp_enabled: bool = Field(False, alias="HARNESS_FCC_MCP_ENABLED")
    # Epic 0b (PR #4453): emit dig/self_model into source_fetches. Default on
    # (PR #4665): live has run it since the Epic 0b switch-on, prediction's
    # fetches_outside settle already skips these rows, and Epic 1 depends on it.
    # Read at tracker construct time from the environment
    # (orion/harness/reading_receipts.py); mirrored here for operators.
    harness_internal_source_fetches_enabled: bool = Field(
        True, alias="HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED"
    )
    harness_aitown_enabled: bool = Field(False, alias="HARNESS_AITOWN_ENABLED")
    # Semantic self-indexing MCPs — read at spawn time from the environment in
    # orion/harness/fcc_motor; mirrored here so operators see effective flags.
    harness_fcc_gitnexus_enabled: bool = Field(False, alias="HARNESS_FCC_GITNEXUS_ENABLED")
    harness_fcc_context_mode_enabled: bool = Field(False, alias="HARNESS_FCC_CONTEXT_MODE_ENABLED")
    harness_fcc_context_mode_dir: str = Field(
        "/var/lib/orion/context-mode", alias="HARNESS_FCC_CONTEXT_MODE_DIR"
    )
    harness_fcc_context_mode_hooks_enabled: bool = Field(
        False, alias="HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED"
    )
    # orion-introspect MCP; read at spawn time by orion/introspect/binding.py.
    harness_fcc_introspect_enabled: bool = Field(True, alias="HARNESS_FCC_INTROSPECT_ENABLED")
    # Opt-in CLAUDE_CONFIG_DIR override for the FCC claude subprocess, read
    # directly from the environment by
    # orion.fcc.context_budget.orion_fcc_claude_config_dir; mirrored here so
    # operators see the effective value. Empty by default -- this container
    # already isolates Claude Code's own default via the harness-claude-config
    # volume mounted at /root/.claude (see docker-compose.yml).
    harness_fcc_claude_config_dir: str = Field(
        "", alias="HARNESS_FCC_CLAUDE_CONFIG_DIR"
    )
    # --setting-sources for the FCC claude subprocess, read directly from the
    # environment by orion.fcc.claude_spawn.setting_sources_argv; mirrored
    # here so operators see the effective value. Default skips the repo's
    # own project-level CLAUDE.md/hooks (not needed for a headless cognition
    # turn, not a safety regression since the repo mount here is read-only).
    harness_fcc_setting_sources: str = Field(
        "user,local", alias="HARNESS_FCC_SETTING_SOURCES"
    )
    # Orion's repo sub-agent via --agents (#3650), read directly from the
    # environment by orion.fcc.claude_spawn.fcc_agents_argv; mirrored here so
    # operators see the effective value.
    harness_fcc_repo_agent_enabled: bool = Field(
        True, alias="HARNESS_FCC_REPO_AGENT_ENABLED"
    )
    # Auto-memory off for Hub chat-reply turns only, read directly from the
    # environment by orion.harness.fcc_motor.chat_auto_memory_disabled;
    # mirrored here so operators see the effective value.
    harness_fcc_chat_disable_auto_memory: bool = Field(
        True, alias="HARNESS_FCC_CHAT_DISABLE_AUTO_MEMORY"
    )
    # Repeat-failing-call breaker threshold, read directly from the environment
    # by orion.harness.fcc_motor.repeat_failure_threshold; mirrored here so
    # operators see the effective value. 0 disables.
    # str, not int: an empty value means "default" to the motor and must not
    # fail settings validation at boot.
    harness_fcc_repeat_failure_threshold: str = Field(
        "3", alias="HARNESS_FCC_REPEAT_FAILURE_THRESHOLD"
    )
    # Reading-only turns only (seed c31227dc, 2026-10-14), read by
    # orion.harness.fcc_motor.reading_refetch_limit / reading_tool_window_fraction:
    # successful WebFetches of one URL before a repeat is blocked, and the share
    # of the turn budget after which new tool calls are blocked. 0 disables each.
    harness_fcc_reading_refetch_limit: str = Field("1", alias="HARNESS_FCC_READING_REFETCH_LIMIT")
    harness_fcc_reading_tool_window_fraction: str = Field(
        "0.5", alias="HARNESS_FCC_READING_TOOL_WINDOW_FRACTION"
    )

    # Warm Claude Code pool for Hub chat replies (spec L5; orion/harness/fcc_warm_pool.py).
    # Chat-reply turns borrow a long-lived claude process instead of spawning one,
    # skipping ~3.4 s of MCP server start-up. Any pool failure falls back to the
    # per-turn spawn. false = every turn spawns, as before.
    harness_fcc_chat_warm_pool_enabled: bool = Field(True, alias="HARNESS_FCC_CHAT_WARM_POOL_ENABLED")
    # Processes kept warm. 1 = observed chat concurrency (220 chat turns over 30
    # days, never two at once). Each one keeps its own MCP servers running.
    harness_fcc_chat_warm_pool_size: int = Field(1, ge=1, le=8, alias="HARNESS_FCC_CHAT_WARM_POOL_SIZE")
    # Recycle a process after this many turns or this many seconds (bounds memory growth).
    harness_fcc_chat_warm_pool_max_turns: int = Field(50, ge=1, alias="HARNESS_FCC_CHAT_WARM_POOL_MAX_TURNS")
    harness_fcc_chat_warm_pool_max_age_sec: float = Field(
        3600.0, gt=0.0, alias="HARNESS_FCC_CHAT_WARM_POOL_MAX_AGE_SEC"
    )
    # Model label warmed at governor start (a ~/.fcc/.env key or "<backend>/<route>").
    # The first chat turn asking for another model/window retargets the slot.
    harness_fcc_chat_warm_pool_model_label: str = Field(
        "MODEL_SONNET", alias="HARNESS_FCC_CHAT_WARM_POOL_MODEL_LABEL"
    )
    # Container-local relay port (bound to 127.0.0.1, never published).
    harness_fcc_chat_warm_pool_relay_port: int = Field(
        7157, ge=1, le=65535, alias="HARNESS_FCC_CHAT_WARM_POOL_RELAY_PORT"
    )
    # How long a fresh process may take to start its MCP servers.
    harness_fcc_chat_warm_pool_spawn_timeout_sec: float = Field(
        90.0, gt=0.0, alias="HARNESS_FCC_CHAT_WARM_POOL_SPAWN_TIMEOUT_SEC"
    )
    # Per-turn /clear handshake budget; on overrun the turn spawns instead.
    harness_fcc_chat_warm_pool_clear_timeout_sec: float = Field(
        5.0, gt=0.0, alias="HARNESS_FCC_CHAT_WARM_POOL_CLEAR_TIMEOUT_SEC"
    )

    # Claude's read-only tools in Hub chat, gated by Orion's consent (Patch 1b of
    # docs/superpowers/specs/2026-11-12-claude-hub-tools-orion-consent-design.md; app/claude_tools_listener.py).
    # The broker checks Orion's grant ($ORION_DIG_HOME/self/claude_grants.jsonl), asks Orion over
    # orion:prime:consent:request when the grant is "ask", runs a fixed reader, caps, redacts and audits.
    # false: every call is refused ("switched off"); it never grants on Orion's behalf. Shipped ON.
    claude_tools_enabled: bool = Field(True, alias="CLAUDE_TOOLS_ENABLED")
    channel_claude_tool_request: str = Field("orion:claude:tool:request", alias="CHANNEL_CLAUDE_TOOL_REQUEST")
    # No answer from Orion within this many seconds is a no (Claude's MCP call times out at 60 s).
    claude_tools_consent_deadline_sec: float = Field(40.0, gt=0.0, le=55.0, alias="CLAUDE_TOOLS_CONSENT_DEADLINE_SEC")
    # Per Claude turn (one room request): tool calls, and of those, asks to Orion.
    claude_tools_max_calls_per_turn: int = Field(6, ge=0, le=50, alias="CLAUDE_TOOLS_MAX_CALLS_PER_TURN")
    claude_tools_max_asks_per_turn: int = Field(3, ge=0, le=20, alias="CLAUDE_TOOLS_MAX_ASKS_PER_TURN")

    # (D) embodiment: publish a deliberate approach intent on the turn correlation_id
    # after a finalized relational turn. Default-off, fail-open (never breaks a turn).
    embodiment_d_finalize_enabled: bool = Field(False, alias="EMBODIMENT_D_FINALIZE_ENABLED")

    # Scratch wiki daily archive pass (Swing 3, spec 2026-12-25-orion-wiki-scratch-design.md).
    # Deterministic, no LLM. Ships false until Swing 1 has live opens so new pages are not archived early.
    orion_wiki_archive_enabled: bool = Field(False, alias="ORION_WIKI_ARCHIVE_ENABLED")
    orion_wiki_archive_days: int = Field(30, ge=1, alias="ORION_WIKI_ARCHIVE_DAYS")
    orion_wiki_archive_interval_sec: float = Field(86400.0, ge=0.0, alias="ORION_WIKI_ARCHIVE_INTERVAL_SEC")


settings = HarnessGovernorSettings()
logger.info(
    "Loaded orion-harness-governor settings service=%s v=%s port=%s",
    settings.service_name,
    settings.service_version,
    settings.port,
)
