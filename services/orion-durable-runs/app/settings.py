from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

from orion.schemas.durable_run import DURABLE_RUN_REQUEST_CHANNEL, DURABLE_RUN_STATE_CHANNEL
from orion.schemas.temporal_self import NOW_DEFAULT_MAX_ITEMS, NOW_MAX_ITEMS


class Settings(BaseSettings):
    project: str = Field("orion-athena", alias="PROJECT")
    service_name: str = Field("orion-durable-runs", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    orion_bus_url: str = Field("redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    # RPC-health snapshot publish (orion:rpc_health:snapshot) of the long-lived rpc_bus:
    # runner rpc_request calls + GPU pool lease RPCs (no HTTP hops since 4.5). Mesh transport
    # coverage of docs/superpowers/specs/2026-09-24-metacog-capture-and-transport-ewma-
    # baseline-design.md. Defaults match .env_example.
    rpc_health_publish_enabled: bool = Field(True, alias="RPC_HEALTH_PUBLISH_ENABLED")
    rpc_health_publish_interval_sec: float = Field(30.0, gt=0.0, alias="RPC_HEALTH_PUBLISH_INTERVAL_SEC")
    # Per-hop channel_latency in each snapshot. RpcHealthSnapshotV1 is extra="forbid":
    # orion-signal-gateway and orion-equilibrium-service must already run PR #2312's build.
    rpc_health_channel_latency_enabled: bool = Field(True, alias="RPC_HEALTH_CHANNEL_LATENCY_ENABLED")
    postgres_uri: str = Field(..., alias="POSTGRES_URI")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # Master switch. Off = the service heartbeats and answers /health but
    # consumes nothing; every kickoff sits unanswered on the request channel.
    enabled: bool = Field(True, alias="DURABLE_RUNS_ENABLED")
    # On boot, unfinished unadmitted runs on durable_runner_open_runs are picked
    # back up. GPU-booked runs resume from durable_admission_runs. This is the
    # whole point of the service.
    resume_on_boot: bool = Field(True, alias="DURABLE_RUNS_RESUME_ON_BOOT")
    # And again every N seconds, for runs whose last node attempt failed
    # (Hub was away mid-turn, the graph did not answer) -- a failed node
    # leaves the thread with the same next node, so the sweep re-invokes it.
    resume_sweep_sec: float = Field(120.0, gt=0.0, alias="DURABLE_RUNS_RESUME_SWEEP_SEC")
    # A checkpoint older than this is abandoned, not resumed: a day-old
    # curiosity run resuming into a different day's material is not
    # continuity, it is a ghost (design doc MQ2/MQ3).
    max_age_hours: float = Field(24.0, gt=0.0, alias="DURABLE_RUNS_MAX_AGE_HOURS")
    # LangGraph checkpoint pruning (app/checkpoint_prune.py): keeps each thread's newest checkpoint,
    # its pending writes and the blobs it names; older history is what the saver's reads pay
    # for. off | dry_run (log what it would delete) | apply.
    checkpoint_prune_mode: Literal["off", "dry_run", "apply"] = Field(
        "dry_run", alias="DURABLE_RUNS_CHECKPOINT_PRUNE_MODE")
    checkpoint_prune_interval_sec: float = Field(3600.0, gt=0.0, alias="DURABLE_RUNS_CHECKPOINT_PRUNE_INTERVAL_SEC")
    # The harness turn RPC to Hub. Hub's own investigation budget is 8840s
    # (HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC); this sits above it so the
    # runner never gives up on a turn Hub is still running.
    turn_rpc_timeout_sec: float = Field(8940.0, gt=0.0, alias="DURABLE_RUNS_TURN_RPC_TIMEOUT_SEC")
    # Orion's own graph, for read_turn_result. Same host/port/name Hub uses
    # (HUB_CURIOSITY_GRAPH_*); blank host = graph half off, same as Hub.
    graph_host: str = Field("", alias="DURABLE_RUNS_GRAPH_HOST")
    graph_port: int = Field(6379, alias="DURABLE_RUNS_GRAPH_PORT")
    graph_own: str = Field("orion_worldview", alias="DURABLE_RUNS_GRAPH_OWN")

    # Admitted runs (resource admission) are driven here on GPU pool holds (stage 4.5): the pool is
    # the only scheduler. The broker, widening and gpu2 elastic keys were deleted with the broker.
    admission_enabled: bool = Field(False, alias="DURABLE_RUNS_ADMISSION_ENABLED")
    admission_tick_sec: float = Field(5.0, gt=0.0, alias="DURABLE_RUNS_ADMISSION_TICK_SEC")
    # Body economy Patch A5: want-family runs (curiosity investigate -> infer, self-inquiry -> ask,
    # self-sense eval -> sense, journal compose -> make) open an act in grammar_acts at their first
    # pool grant and close it at their terminal (app/run_acts.py). false -> no act events.
    durable_act_emit_enabled: bool = Field(True, alias="ORION_DURABLE_ACT_EMIT_ENABLED")
    # How often a working run heartbeats its pool hold (must be at most half the pool's
    # hold_lease_ttl_sec, checked at startup) and how often a Door-A hold is kept alive.
    lease_heartbeat_sec: float = Field(15.0, gt=0.0, alias="DURABLE_RUNS_LEASE_HEARTBEAT_SEC")
    # A run waiting in the pool's queue is woken by the pool's "granted" event for its holder.
    # This is only the missed-event fallback: one pool status read per waiting run per interval.
    hold_status_poll_sec: float = Field(60.0, gt=0.0, alias="DURABLE_RUNS_HOLD_STATUS_POLL_SEC")
    # Door-A: how long a completed run's hold is kept for Hub's outreach composition before
    # durable-runs releases it itself (Hub normally releases it within minutes).
    outreach_hold_max_sec: float = Field(1800.0, gt=0.0, alias="DURABLE_RUNS_OUTREACH_HOLD_MAX_SEC")
    # A hold request the pool could not take -- unreachable (RPC timeout), or a refusal that is
    # about the pool rather than the run (version skew "invalid:*", a config roll's
    # "unknown_class") -- keeps the run waiting and asks again after base * 2^(n-1) seconds,
    # capped at max. Each refusal is a visible run.waiting_resource event with the reason.
    pool_retry_base_sec: float = Field(15.0, gt=0.0, alias="DURABLE_RUNS_POOL_RETRY_BASE_SEC")
    pool_retry_max_sec: float = Field(300.0, gt=0.0, alias="DURABLE_RUNS_POOL_RETRY_MAX_SEC")
    retry_max_attempts: int = Field(3, ge=1, le=20, alias="DURABLE_RUNS_RETRY_MAX_ATTEMPTS")
    # The pool taking a run's hold back mid-node (recall past its grace, lost heartbeat) is not an
    # attempt; this bounds how often one run may be taken back and replayed. 0 = unbounded.
    hold_max_takebacks: int = Field(12, ge=0, le=1000, alias="DURABLE_RUNS_HOLD_MAX_TAKEBACKS")
    retry_base_sec: float = Field(30.0, gt=0.0, alias="DURABLE_RUNS_RETRY_BASE_SEC")
    # A step's RPC published to nobody (the answering service restarting in a deploy): the run
    # hands its hold back, waits BASE * 2^(n-1) s (capped at MAX) and replays the step -- no
    # attempt spent -- at most MAX_TRIES times per run, then fails as any transport error does.
    # Defaults wait 60+120+240+300+300+300 s (~22 min). 0 tries = off.
    listener_wait_max_tries: int = Field(6, ge=0, le=100, alias="DURABLE_RUNS_LISTENER_WAIT_MAX_TRIES")
    listener_wait_base_sec: float = Field(60.0, gt=0.0, alias="DURABLE_RUNS_LISTENER_WAIT_BASE_SEC")
    listener_wait_max_sec: float = Field(300.0, gt=0.0, alias="DURABLE_RUNS_LISTENER_WAIT_MAX_SEC")
    retry_max_sec: float = Field(300.0, gt=0.0, alias="DURABLE_RUNS_RETRY_MAX_SEC")
    # Admitted runs: a run is failed terminally once it has at least
    # RESUME_MAX_FAILURES resume failures since its last real node progress
    # AND the first of them is RESUME_MIN_FAILURE_SPAN_SEC old. Both are
    # needed: the reconcile loop wakes early on other runs' activity, so a
    # count alone could fail healthy runs in a brief infrastructure outage.
    resume_max_failures: int = Field(10, ge=1, le=1000, alias="DURABLE_RUNS_RESUME_MAX_FAILURES")
    resume_min_failure_span_sec: float = Field(600.0, ge=0.0, alias="DURABLE_RUNS_RESUME_MIN_FAILURE_SPAN_SEC")
    # Connection pools. The checkpointer pool is shared by checkpoint reads/writes and every store.
    # Run claims (a session advisory lock held for the whole drive, often a model turn of minutes)
    # get their own pool, so N active runs can never pin the shared pool. Live 2026-12-08: 7-9
    # active runs held all 8 shared connections; 150 runs failed with PoolTimeout.
    checkpoint_pool_max: int = Field(16, ge=2, le=100, alias="DURABLE_RUNS_CHECKPOINT_POOL_MAX")
    claim_lock_pool_max: int = Field(32, ge=1, le=200, alias="DURABLE_RUNS_CLAIM_LOCK_POOL_MAX")
    # How long a claim waits for a lock connection. On timeout the run is skipped this tick
    # (the next reconcile tick drives it), never failed.
    claim_lock_wait_sec: float = Field(5.0, gt=0.0, le=60.0, alias="DURABLE_RUNS_CLAIM_LOCK_WAIT_SEC")

    # cortex-orch's public request channel: the compactor digest and other verb calls the
    # runner makes go here. Same value as cortex-exec's CORTEX_REQUEST_CHANNEL.
    cortex_request_channel: str = Field("orion:cortex:request", alias="CORTEX_REQUEST_CHANNEL")
    # reverie.visual: how long the runner waits on one orion-thought stage RPC (prepare runs
    # interpret, caption runs the vision caption). generate waits max(this, brief.timeout_sec).
    # A timeout is a retry (backoff, no attempt spent), bounded only by the run's deadline.
    reverie_visual_step_timeout_sec: float = Field(600.0, gt=0.0, alias="DURABLE_RUNS_REVERIE_VISUAL_STEP_TIMEOUT_SEC")
    # dream.carry: how long past the carry's deadline the finish step (orion-dream writes the dream
    # with the hops made so far) keeps retrying, so a partial carry is still written.
    dream_carry_finish_grace_sec: float = Field(1800.0, ge=0.0, alias="DREAM_CARRY_FINISH_GRACE_SEC")
    # dream.carry image hops: children per hop (first included) after retryable misses (heat, busy),
    # and the least carry time left worth a fresh child.
    dream_carry_child_max_attempts: int = Field(3, ge=1, le=10, alias="DREAM_CARRY_CHILD_MAX_ATTEMPTS")
    dream_carry_child_min_window_sec: float = Field(900.0, ge=0.0, alias="DREAM_CARRY_CHILD_MIN_WINDOW_SEC")
    # One dream child's window (capped at REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC), and the least wait
    # before a replacement child, so waking paintings get thought's single slot in between.
    dream_carry_child_window_sec: float = Field(2400.0, gt=0.0, alias="DREAM_CARRY_CHILD_WINDOW_SEC")
    dream_carry_child_retry_gap_sec: float = Field(900.0, ge=0.0, alias="DREAM_CARRY_CHILD_RETRY_GAP_SEC")
    # dream.carry reads Orion's now (#3972): GET /temporal-self/now?organ=dream once before hop 0 (reader_run_ref
    # dream_carry:<run_id>), shown to the opening hop; its cites are posted to /temporal-self/now/use at finish,
    # which closes the read. false: no read, no close, the opening prompt is the pre-#3972 one.
    dream_carry_now_enabled: bool = Field(True, alias="DREAM_CARRY_NOW_ENABLED")

    # Memory episode redesign Stage 1 (2026-10-02, SHADOW): subscribe orion:memory:episode:closed
    # and distill each closed episode into episode_memory* tables. Kill switch: false stops new
    # submissions (runs already accepted still finish). Nothing live reads those tables.
    memory_episode_writer_enabled: bool = Field(True, alias="MEMORY_EPISODE_WRITER_ENABLED")
    memory_episode_closed_channel: str = Field("orion:memory:episode:closed", alias="CHANNEL_MEMORY_EPISODE_CLOSED")
    memory_episode_distill_route: str = Field("memory_distill", alias="MEMORY_EPISODE_DISTILL_ROUTE")
    memory_episode_distill_timeout_sec: float = Field(600.0, gt=0.0, le=900.0, alias="MEMORY_EPISODE_DISTILL_TIMEOUT_SEC")
    memory_episode_distill_max_tokens: int = Field(8192, gt=0, alias="MEMORY_EPISODE_DISTILL_MAX_TOKENS")
    memory_episode_distill_deadline_hours: float = Field(20.0, gt=0.0, lt=24.0,
                                                         alias="MEMORY_EPISODE_DISTILL_DEADLINE_HOURS")
    llm_intake_channel: str = Field("orion:exec:request:LLMGatewayService", alias="CHANNEL_LLM_INTAKE")
    # Reconciler: resubmits closed episodes with no distill run (lost close event or a failed run)
    # as a NEW durable attempt, at most MEMORY_EPISODE_DISTILL_MAX_ATTEMPTS per episode.
    memory_episode_reconcile_interval_sec: float = Field(900.0, gt=0.0, alias="MEMORY_EPISODE_RECONCILE_INTERVAL_SEC")
    memory_episode_distill_max_attempts: int = Field(3, ge=1, le=10, alias="MEMORY_EPISODE_DISTILL_MAX_ATTEMPTS")
    # Memory Stage 2 referents (orion/memory/referents). Each acceptance rule has its own switch.
    memory_referents_enabled: bool = Field(True, alias="MEMORY_REFERENTS_ENABLED")
    memory_alias_grounding_auto_accept: bool = Field(True, alias="MEMORY_ALIAS_GROUNDING_AUTO_ACCEPT")
    memory_cooccurrence_auto_accept: bool = Field(True, alias="MEMORY_COOCCURRENCE_AUTO_ACCEPT")
    # Corrections supersede at write time (issues #3587, #3659; orion/memory/episode/supersede.py): after
    # the distill answer, a 3-vote local classification per candidate pair on the same hold; only a
    # unanimous, confident update/correction retires the older row in the persist transaction, and only
    # while the latest precision eval passed. No index or a failed answer = propose only (never a
    # word-only fallback). MAX_CHECKS caps MODEL CALLS per episode (1-3 per pair).
    memory_supersede_enabled: bool = Field(True, alias="MEMORY_SUPERSEDE_ENABLED")
    # Apply-only switch (#4101, #4147): off = the check still runs and proposes (audit rows, held links)
    # but nothing is applied. Off until Juniper says yes to write-time apply with no per-pair review.
    memory_supersede_apply: bool = Field(False, alias="MEMORY_SUPERSEDE_APPLY")
    memory_supersede_chroma_url: str = Field("http://orion-athena-vector-db:8000", alias="MEMORY_SUPERSEDE_CHROMA_URL")
    memory_supersede_embed_url: str = Field("http://orion-athena-vector-host:8320/embedding",
                                            alias="MEMORY_SUPERSEDE_EMBED_URL")
    memory_supersede_collection: str = Field("orion_lived_memory", alias="MEMORY_SUPERSEDE_COLLECTION")
    memory_supersede_max_checks: int = Field(36, ge=0, le=90, alias="MEMORY_SUPERSEDE_MAX_CHECKS")
    # Situation graph step 2 (spec 2026-10-07-situation-graph-design.md, SHADOW): one self-driven
    # LangGraph thread per day that keeps Orion's running situation and projects it to Redis
    # orion:situation:latest + bus orion:situation:state. Nothing reads it until step 3.
    situation_graph_enabled: bool = Field(True, alias="SITUATION_GRAPH_ENABLED")
    situation_tick_sec: float = Field(900.0, gt=0.0, alias="SITUATION_TICK_SEC")
    situation_default_ttl_hours: float = Field(48.0, gt=0.0, alias="SITUATION_DEFAULT_TTL_HOURS")
    situation_prime_timeout_sec: float = Field(0.4, gt=0.0, alias="SITUATION_PRIME_TIMEOUT_SEC")
    situation_retention_days: int = Field(2, ge=1, le=30, alias="SITUATION_RETENTION_DAYS")
    situation_redis_ttl_sec: int = Field(604800, gt=0, alias="SITUATION_REDIS_TTL_SEC")
    chat_history_turn_channel: str = Field("orion:chat:history:turn", alias="CHANNEL_CHAT_HISTORY_TURN")
    # A home-camera face match counts as where Juniper is for this long (2026-10-09). Short on
    # purpose: she can leave without saying so, and after this Orion claims nothing.
    situation_sighting_hold_hours: float = Field(2.0, gt=0.0, alias="SITUATION_SIGHTING_HOLD_HOURS")
    identity_sighting_channel: str = Field("orion:vision:identity:sighting", alias="CHANNEL_IDENTITY_SIGHTING")
    # Temporal Self rev 4, order 3 "R2/R3 core" (PR #2369): a second self-driven thread
    # (temporal_self:orion:<local date>) whose `regulate` node classifies arousal (engaged / idle /
    # strained / unknown) every TEMPORAL_SELF_TICK_SEC and on each Juniper turn, and writes Redis
    # orion:regulation:latest. No dial reads it yet (spec order 6). Kill switch: TEMPORAL_SELF_ENABLED.
    temporal_self_enabled: bool = Field(True, alias="TEMPORAL_SELF_ENABLED")
    temporal_self_tick_sec: float = Field(120.0, gt=0.0, alias="TEMPORAL_SELF_TICK_SEC")
    temporal_self_retention_days: int = Field(2, ge=1, le=30, alias="TEMPORAL_SELF_RETENTION_DAYS")
    # Orion's local day for the thread bucket; same key and default as cortex-exec and Hub.
    orion_situation_timezone: str = Field("America/Denver", alias="ORION_SITUATION_TIMEZONE")
    # Prime can look (POST /prime/look-answer, app/camera_answers.py): false = the route answers 404 and nothing is stored. The same key is in
    # orion-vision-council and orion-mind (turned on last).
    prime_look_enabled: bool = Field(False, alias="PRIME_LOOK_ENABLED")
    # Off: arousal reads `unknown` (reason "disabled"), which every future reader treats as
    # "arousal unavailable" -> its pre-arousal behaviour.
    regulation_arousal_enabled: bool = Field(True, alias="ORION_REGULATION_AROUSAL_ENABLED")
    # Engaged/idle boundary: the dream's own DREAM_IDLE_MINUTES (owner services/orion-dream/
    # .env_example; scripts/check_env_key_single_source.py fails if this copy drifts).
    dream_idle_minutes: float = Field(45.0, ge=0.0, alias="DREAM_IDLE_MINUTES")
    # S2: summed GPU pool queue depth at or above this floor for this long is strain. Floor 2, not
    # 1: a single stuck queued lease (live 10-09: {"diffusion": 1} for ~2 h) is not load.
    regulation_strained_gpu_queue_min: int = Field(2, ge=1, alias="ORION_REGULATION_STRAINED_GPU_QUEUE_MIN")
    regulation_strained_gpu_queue_sec: float = Field(300.0, ge=0.0, alias="ORION_REGULATION_STRAINED_GPU_QUEUE_SEC")
    # Leaving strained needs every strain input fresh and clear this long.
    regulation_strained_clear_sec: float = Field(600.0, ge=0.0, alias="ORION_REGULATION_STRAINED_CLEAR_SEC")
    # Redis TTL of orion:regulation:latest: 3 ticks. A missing key reads as unknown.
    regulation_redis_ttl_sec: int = Field(360, gt=0, alias="ORION_REGULATION_REDIS_TTL_SEC")
    # Temporal Self patch 3 (PR #2369 rev 4): the `chronicle` node runs the pure chronology reducer
    # (orion/temporal_self) live on the same thread, after `regulate`. Kill switch:
    # TEMPORAL_SELF_CHRONICLE_ENABLED (regulation keeps running). Tables:
    # services/orion-sql-db/manual_migration_temporal_self_v1.sql.
    temporal_self_chronicle_enabled: bool = Field(True, alias="TEMPORAL_SELF_CHRONICLE_ENABLED")
    # Strain loop part 1 (docs/superpowers/specs/2026-10-20-strain-loop-design.md): the regulate
    # node writes a row when a strain cause joins an episode (or seeds one), and the chronicle folds
    # arousal_transition rows into one `strain` arc per episode (chat stance cue, Day letter,
    # reverie). Off: no cause rows, no strain arcs; level rows and arousal are unchanged.
    temporal_self_strain_arcs_enabled: bool = Field(True, alias="TEMPORAL_SELF_STRAIN_ARCS_ENABLED")
    # Felt state (body economy design Organ 5, "Where Orion sees it"): the physiology node writes a
    # body_binding row when a constraint's price starts, changes, keeps or stops binding, and the
    # chronicle folds them into one `binding` arc per constraint episode (chat stance cue, Day
    # letter, recent arcs). Awareness only: no price or gate reads it. Off: no rows, no arcs.
    temporal_self_binding_arcs_enabled: bool = Field(True, alias="TEMPORAL_SELF_BINDING_ARCS_ENABLED")
    # Self-monitor organ patch 2 (docs/superpowers/specs/2026-10-20-self-monitor-organ-design.md): the
    # `self_monitor` node of the temporal_self.update thread reads Orion's settled bets (7 days) at most
    # once per SELF_MONITOR_INTERVAL_SEC, publishes the held SelfMonitorStateV1 to Redis
    # orion:self_monitor:latest (TTL 3 h) and GET /self_monitor/state, appends one row to
    # substrate_self_monitor_history (pruned past SELF_MONITOR_HISTORY_RETENTION_DAYS), and writes a
    # faculty_status_changed row per held status change, which the chronicle folds into `faculty` arcs.
    # Off: no state, nothing published, no rows, faculty arcs not read (readers see absent = unknown).
    self_monitor_enabled: bool = Field(True, alias="SELF_MONITOR_ENABLED")
    self_monitor_interval_sec: float = Field(3600.0, ge=60.0, alias="SELF_MONITOR_INTERVAL_SEC")
    self_monitor_timeout_sec: float = Field(120.0, gt=0.0, alias="SELF_MONITOR_TIMEOUT_SEC")
    self_monitor_history_retention_days: int = Field(30, ge=1, alias="SELF_MONITOR_HISTORY_RETENTION_DAYS")
    # Evolving self, Patch 6 (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 8): how
    # Orion is running right now, built from stored rows into Redis orion:self:operational:latest
    # (app/operational_self.py) and shown in chat and stance beside their own self-definition.
    # Off: one snapshot saying so is written at start, and both prompts print nothing.
    operational_self_state_enabled: bool = Field(True, alias="OPERATIONAL_SELF_STATE_ENABLED")
    # Orion plays Zelda (docs/superpowers/specs/2026-10-22-orion-plays-zelda-design.md section F): the
    # chronicle reads orion-hub's retro_play_sessions as source `retro_play`, one `play` arc per
    # finished Retro session (chat stance cue, recent arcs, Day letter count). Off: not read.
    temporal_self_retro_play_enabled: bool = Field(True, alias="TEMPORAL_SELF_RETRO_PLAY_ENABLED")
    # Game company patch 3: the chronicle reads orion-hub's retro_watch_look as source `retro_look` (only notes a
    # line turn checked and found to hold), opening and refreshing the sitting's `play` arc. false -> not read.
    temporal_self_retro_look_enabled: bool = Field(True, alias="TEMPORAL_SELF_RETRO_LOOK_ENABLED")
    # Episodes from the street (walkway follow-ups spec PR #2763 item 1): the chronicle reads notable
    # outside events as source `street_event` (spot-check-gated motion stories, doorbell rings, graded
    # handoffs with p < 0.05), one `street` arc each, labelled "Outside (<camera>)". Off: not read,
    # episodes are room-only again. The cap bounds street arcs per local day (first come first kept).
    temporal_self_street_episodes_enabled: bool = Field(True, alias="TEMPORAL_SELF_STREET_EPISODES_ENABLED")
    temporal_self_street_episodes_per_day: int = Field(12, ge=0, le=200, alias="TEMPORAL_SELF_STREET_EPISODES_PER_DAY")
    # Office sessions (office camera design PR #3127 step B): the final vision_office_session row of a
    # visit labels the office company arc with who probably was there and what they did. Off: the
    # source is not read and the arc keeps its old label (a confirmed identity only).
    temporal_self_office_sessions_enabled: bool = Field(True, alias="TEMPORAL_SELF_OFFICE_SESSIONS_ENABLED")
    # Missing chronology arcs (docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md, PR 2):
    # fold review/roam/carry arcs and Expecting's expectation_result into Temporal Self.
    # false -> stop folding those 3 arc kinds and expectation_result immediately (embodied_roam/action fall back to context).
    temporal_self_expanded_arcs_enabled: bool = Field(True, alias="TEMPORAL_SELF_EXPANDED_ARCS_ENABLED")
    # Orion's now (docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, Part A patch 1):
    # GET /temporal-self/now (the few most salient experiences of other organs since a reader last
    # looked; every read is stored in experience_shown) and POST /temporal-self/now/use (a reader's
    # cites, checked against what it was shown; valid ones stored in experience_use). Off: both return
    # 404 and readers keep their current inputs; the tables, salience and the new sources stay.
    temporal_self_now_enabled: bool = Field(True, alias="TEMPORAL_SELF_NOW_ENABLED")
    # Server-side cap on items returned by GET /temporal-self/now (bounded by NOW_MAX_ITEMS=32).
    # 32 since Feeling Patch 2 (issue #5637). It was held at 24 for the attention winner test, closed on 2026-12-24, and for the
    # "Who am I now?" sitting (issue #5679), which no longer shows curiosity's now (evolving-self spec, Rev 11).
    temporal_self_now_max_items: int = Field(NOW_DEFAULT_MAX_ITEMS, ge=1, le=NOW_MAX_ITEMS, alias="TEMPORAL_SELF_NOW_MAX_ITEMS")
    # The share of now reads shown in random order, after the rows are picked (issue #5155, A7; Juniper 2026-12-15). Only
    # this separates "good ranking" from "read first". 0: every read in the ranked order.
    now_shuffle_share: float = Field(0.1, ge=0.0, le=1.0, alias="NOW_SHUFFLE_SHARE")
    # The way round (docs/superpowers/plans/2026-12-31-way-round-build.md), part 6a: the now shows the stored sentence of a curiosity run
    # and of a memory, looked up when it is read (app/way_round_store.py). false: the labels are the ones without it.
    way_round_words_enabled: bool = Field(False, alias="WAY_ROUND_WORDS_ENABLED")
    # Part 6b: a reader that sends about= gets up to 3 rows that a stored link ties to what it is about, and so does the standing picture.
    # Needs manual_migration_way_round_seats_v1.sql. false: about= is ignored, and nothing is read or stored for it.
    way_round_seats_enabled: bool = Field(False, alias="WAY_ROUND_SEATS_ENABLED")
    # Link writers, the working context and its snapshots, every 15 minutes (app/experience_graph.py). false: no new
    # links or snapshots, GET /working-context is 404; stored rows stay.
    experience_graph_enabled: bool = Field(True, alias="EXPERIENCE_GRAPH_ENABLED")
    # Layer A2 serialized FalkorDB projection into orion_experience (app/experience_graph_falkor.py, issue #5568).
    # Ships false until lasting-node writers produce pair_count >= 5 and live FalkorDB sync is enabled.
    experience_graph_falkor_enabled: bool = Field(False, alias="EXPERIENCE_GRAPH_FALKOR_ENABLED")
    # Layer A4 periodic act_links writer, daily >= 90-day pruner, and blind-gate drop count logger
    # (app/act_links_sync.py, issue #5567). false: loop does not start; stored rows stay.
    act_links_sync_enabled: bool = Field(True, alias="ACT_LINKS_SYNC_ENABLED")
    act_links_retention_days: int = Field(90, ge=90, alias="ACT_LINKS_RETENTION_DAYS")
    # Give back model calls that were reserved and never settled, and delete refusals older than 7 days, every 5
    # minutes (app/call_budget_sweeper.py, issue #5619). false: a dead caller's calls use up the day for 24 hours.
    call_budget_sweeper_enabled: bool = Field(True, alias="MODEL_CALL_SWEEPER_ENABLED")
    # How many of the 600 daily model calls explorers and investigations may use, 0 to 120. Juniper raises it.
    # orion/exploration/call_budget.py reads the same key from the environment; this field checks it at boot.
    exploration_call_share: int = Field(0, ge=0, le=120, alias="MODEL_CALL_EXPLORATION_SHARE")
    # Work Prime asks for on a thread of its agenda (app/commissions.py, issue #5159 step 7b), one durable run each. orion-explorer needs
    # EXPLORER_INVESTIGATIONS_ENABLED for either. An investigation opens up to 12 records to test one claim: one at a time, at most 4 a day.
    # Its model calls come out of the share above, so none starts while that is 0. false: refused, and a run under way ends.
    exploration_investigations_enabled: bool = Field(False, alias="EXPLORATION_INVESTIGATIONS_ENABLED")
    # Curiosity's replica supports, challenges or refuses one finding. Off until a replicant is shown to disagree (issue #5099).
    exploration_reviews_enabled: bool = Field(False, alias="EXPLORATION_REVIEWS_ENABLED")
    exploration_explorer_url: str = Field("http://orion-athena-explorer:8133", alias="EXPLORATION_EXPLORER_URL")
    # Hub, for curiosity's recent runs (/curiosity/api/runs): what a review reads.
    exploration_hub_url: str = Field("http://100.92.216.81:8080", alias="EXPLORATION_HUB_URL")
    # Rule R33 (orion/exploration/lane_rule.py) for an explorer's model pick: none while a lane it could use is full. Investigations and
    # reviews always keep that rule.
    exploration_pick_lane_rule_enabled: bool = Field(False, alias="EXPLORATION_PICK_LANE_RULE_ENABLED")
    # Prime's presence: store each change orion-mind saves in Redis, tell Prime when the chronicle stored a surprise, and store
    # how long each surprise waited (app/prime_presence.py, issue #5156). false: none of the three.
    prime_presence_enabled: bool = Field(True, alias="PRIME_PRESENCE_ENABLED")
    # Copy each changed item of Prime's work agenda from Redis to prime_agenda_item (app/prime_agenda.py, issue #5158). false: no new
    # rows, and no finding reaches the chronicle.
    prime_agenda_recorder_enabled: bool = Field(True, alias="PRIME_AGENDA_RECORDER_ENABLED")
    # May an unusual change the sentinels saw count as a surprise need of Prime's (orion/prime/hunger.py sentinel_counts)? Off until
    # Juniper opens it. This one alone opens the needs read, the relief learner and Prime's surprise message here. orion-mind has the same
    # setting for its own hunger: deploy that first, then open both.
    sentinel_hunger_road: bool = Field(False, alias="SENTINEL_HUNGER_ROAD")
    # May the working context choose anything? Stays false until the replay has passed (scripts/replay_working_context.py).
    # Nothing reads it as a command yet, so true only logs a warning.
    working_context_steers: bool = Field(False, alias="WORKING_CONTEXT_STEERS")
    # K: consecutive broadcast ticks that open or resume an attention arc (~110 s live). PR #2597 sweep.
    temporal_self_arc_min_ticks: int = Field(3, ge=1, alias="TEMPORAL_SELF_ARC_MIN_TICKS")
    # R: a suspended arc may return within this window, else it closes (PR #2597 sweep: 30, not 180).
    temporal_self_return_window_min: float = Field(30.0, gt=0.0, alias="TEMPORAL_SELF_RETURN_WINDOW_MIN")
    # Conversations suspend after 45 min idle, so their return window must be longer than that.
    temporal_self_conversation_return_window_min: float = Field(
        180.0, gt=0.0, alias="TEMPORAL_SELF_CONVERSATION_RETURN_WINDOW_MIN")
    # Rows are read up to now minus this. Covers sql-writer landing a chat row after its salience
    # trace (live max 141 s) and metacog rows after their trigger (live p99 13 s, max 532 s).
    temporal_self_read_lag_sec: float = Field(300.0, ge=0.0, alias="TEMPORAL_SELF_READ_LAG_SEC")
    # First boot (no stored state) starts reading at local midnight this many days ago.
    temporal_self_backfill_days: int = Field(1, ge=0, le=6, alias="TEMPORAL_SELF_BACKFILL_DAYS")
    temporal_self_event_retention_days: int = Field(180, ge=1, alias="TEMPORAL_SELF_EVENT_RETENTION_DAYS")
    temporal_self_arc_retention_days: int = Field(90, ge=1, alias="TEMPORAL_SELF_ARC_RETENTION_DAYS")
    temporal_self_day_retention_days: int = Field(365, ge=1, alias="TEMPORAL_SELF_DAY_RETENTION_DAYS")
    # R4 runtime immune sweep (PR #2369 rev 4): an `immune` node after `regulate` that, only while
    # arousal is idle and at most every TEMPORAL_SELF_IMMUNE_INTERVAL_SEC, checks 24 h of the
    # glossary's semantic field channels for constant / floor-locked / replayed / decayed-to-zero
    # gauges and records `immune_finding` rows in temporal_self_event. Never fixes anything.
    temporal_self_immune_enabled: bool = Field(True, alias="TEMPORAL_SELF_IMMUNE_ENABLED")
    temporal_self_immune_interval_sec: float = Field(21600.0, gt=0.0, alias="TEMPORAL_SELF_IMMUNE_INTERVAL_SEC")
    # Body economy Patch A3 (docs/superpowers/specs/2026-10-23-organism-body-economy-design.md, Organ 1
    # Body): a `physiology` node after `regulate` reads every constraint (heat, energy, GPU lanes,
    # Juniper's attention, Claude limits) in its own unit with an explicit no_reading, and writes
    # PhysiologyStateV1 to Redis orion:physiology:latest + bus orion:physiology:state (sql-writer
    # table physiology_state). Nothing decides from it yet. false -> no node.
    physiology_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_ENABLED")
    physiology_min_interval_sec: float = Field(100.0, gt=0.0, alias="ORION_PHYSIOLOGY_MIN_INTERVAL_SEC")
    physiology_redis_ttl_sec: int = Field(360, gt=0, alias="ORION_PHYSIOLOGY_REDIS_TTL_SEC")
    physiology_state_channel: str = Field("orion:physiology:state", alias="CHANNEL_PHYSIOLOGY_STATE")
    physiology_heat_soft_line_c: float = Field(31.0, alias="ORION_PHYSIOLOGY_HEAT_SOFT_LINE_C")
    # Juniper-set monthly envelope for Orion's electricity, USD. Empty: no line yet (level only).
    physiology_energy_monthly_envelope_usd: Optional[float] = Field(
        None, ge=0.0, alias="ORION_PHYSIOLOGY_ENERGY_MONTHLY_ENVELOPE_USD")
    physiology_lane_window_sec: float = Field(3600.0, gt=0.0, alias="ORION_PHYSIOLOGY_LANE_WINDOW_SEC")
    # needs-not-cost M5 (Juniper 2026-12-08, Q1): dollars a month of ACTIVITY (spend above the always-on body)
    # Juniper allows. The energy price charges activity against it, and the energy need is activity past it.
    # 0 (or empty outside compose): the old rule (whole forecast vs the envelope; energy need reads no_allowance).
    physiology_energy_activity_allowance_usd: Optional[float] = Field(
        30.0, ge=0.0, alias="ORION_PHYSIOLOGY_ENERGY_ACTIVITY_ALLOWANCE_USD")
    # needs-not-cost Patch 1 (M1 + M2, SHADOW): each physiology tick also computes the need vector and its drive
    # (orion/physiology/needs.py) and puts it on PhysiologyStateV1.needs (table column physiology_state.needs).
    # Nothing decides from it yet. false -> no needs (the field stays None).
    physiology_needs_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_NEEDS_ENABLED")
    # The learning need's source, orion-prediction GET /learning-progress (the same read Prime makes,
    # services/orion-mind PRIME_PREDICTION_URL). Empty: the learning need reads unread.
    physiology_prediction_url: str = Field("http://orion-athena-prediction:8132", alias="ORION_PHYSIOLOGY_PREDICTION_URL")
    # needs-not-cost Patch 2 (M5): charge each want its family's measured energy (p90 of summed wh_by_host over
    # its last 30 days of acts) at the posted energy price. off -> energy stays unpriced on every decision.
    # on | off only: a typo (true, ON with a space) fails at boot instead of silently turning the charge off.
    physiology_energy_charge: Literal["on", "off"] = Field("on", alias="ORION_PHYSIOLOGY_ENERGY_CHARGE")
    # needs-not-cost Patch 3 (M3, SHADOW): learn each family's relief on each need (orion/physiology/relief.py)
    # from the stored need history and act closes, once per interval, into table physiology_need_relief.
    # Debug: GET /physiology/relief. Nothing decides from it yet. false -> no learner (the route reads the table).
    physiology_relief_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_RELIEF_ENABLED")
    physiology_relief_interval_sec: float = Field(86400.0, gt=0.0, alias="ORION_PHYSIOLOGY_RELIEF_INTERVAL_SEC")
    # Leased evals (2026-11-12): operator-class leases (evals) are left out of a lane's level and budget.
    physiology_operator_load_sponsored: bool = Field(True, alias="ORION_PHYSIOLOGY_OPERATOR_LOAD_SPONSORED")
    # Body economy Patch B2 (Organ 2 Budget + Organ 5 strain dial), SHADOW: one price per constraint
    # every physiology tick, published on PhysiologyStateV1 and read by nothing that decides.
    # false -> the Body readings only (Patch A3 behaviour).
    physiology_prices_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_PRICES_ENABLED")
    # Written by scripts/analysis/fit_heat_sensitivity.py --write-config (baked into the image).
    # Missing, malformed, or a host entry older than 30 days -> the heat price is no_reading.
    physiology_heat_sensitivity_path: str = Field(
        "/app/config/physiology/heat_sensitivity.yaml", alias="ORION_PHYSIOLOGY_HEAT_SENSITIVITY_PATH")
    # One attention budget (2026-11-10). The attention:juniper line is JUNIPER_DAILY_CAP in
    # orion/physiology/attention_pacing.py (module-owned: no env copy). "on": its price is the pacing
    # threshold; "shadow" (or anything else): the old dual-ascent price (the pacing one rides in the
    # reading's detail).
    physiology_attention_pacing: str = Field("on", alias="ORION_PHYSIOLOGY_ATTENTION_PACING")
    # Juniper's waking day for that pacing: the Hub's quiet hours' complement (owner services/orion-hub/
    # .env_example; scripts/check_env_key_single_source.py fails if these copies drift).
    hub_endogenous_outreach_quiet_start_hour: int = Field(23, alias="HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR")
    hub_endogenous_outreach_quiet_end_hour: int = Field(8, alias="HUB_ENDOGENOUS_OUTREACH_QUIET_END_HOUR")
    # The claude constraint listens here (producer orion-cocreation-signals).
    claude_limit_channel: str = Field("orion:substrate:claude_limit", alias="CHANNEL_CLAUDE_LIMIT")
    # Body economy Patch C1 (Organ 3 Appetite + Organ 4 Choice), SHADOW: POST /physiology/bid takes a
    # WantV1 and returns a WantDecisionV1 (funded/deferred, lane, prices seen, net, binding constraint,
    # displaced, retry_after, shadow=true) priced against the latest physiology state, and publishes it
    # on CHANNEL_PHYSIOLOGY_WANT_DECISION (sql-writer table want_ledger). Nobody obeys it yet.
    # false -> the route answers 503 and the client returns None (callers keep their own gates).
    physiology_bid_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_BID_ENABLED")
    physiology_want_decision_channel: str = Field(
        "orion:physiology:want:decision", alias="CHANNEL_PHYSIOLOGY_WANT_DECISION")
    # Want families (tier, prior weight, deferrable window, lanes); baked into the image.
    physiology_families_path: str = Field(
        "/app/config/physiology/families.yaml", alias="ORION_PHYSIOLOGY_FAMILIES_PATH")
    # The market's consent gate (attention patch 3d): which acts that are hard to put back may run, and who
    # agreed. Baked into the image. Missing/malformed -> every want WITH a consent request is refused.
    physiology_consent_path: str = Field(
        "/app/config/physiology/consent.yaml", alias="ORION_PHYSIOLOGY_CONSENT_PATH")
    # The act history (grammar_acts, act_downstream_use) is re-read at most this often.
    physiology_bid_history_ttl_sec: float = Field(300.0, gt=0.0, alias="ORION_PHYSIOLOGY_BID_HISTORY_TTL_SEC")
    # A body state older than this is stale: the bid answers physiology_unavailable (never funded).
    physiology_bid_stale_after_sec: float = Field(360.0, gt=0.0, alias="ORION_PHYSIOLOGY_BID_STALE_AFTER_SEC")
    # Body economy Patch C3a, SHADOW: want-family durable runs (curiosity investigate, self-inquiry,
    # self-sense eval, journal compose) bid in-process at submit, mark their act opened at the first
    # grant and release at terminal. Decisions go to want_ledger; admission is unchanged.
    physiology_shadow_bids_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_SHADOW_BIDS_ENABLED")
    # Body economy Patch D (2026-10-30): curiosity investigate runs OBEY their bid. on -> the run bids
    # before asking the GPU pool: funded, or a capacity deferral worth its price, asks the pool (its
    # queue is the queue); a price / sated / net<=0 deferral holds the run and re-bids (at most the
    # family's deferrable window, never dropped); no market answer asks the pool as before.
    # shadow (or anything else) -> the C3a shadow bid at submit, admission unchanged. Needs the market
    # (ORION_PHYSIOLOGY_BID_ENABLED); does not need ORION_PHYSIOLOGY_SHADOW_BIDS_ENABLED.
    physiology_bid_curiosity_investigate: str = Field("on", alias="ORION_PHYSIOLOGY_BID_CURIOSITY_INVESTIGATE")
    # Attention patch 3c (spec 2026-11-07 section 4, decided item 4): reading stage 1 OBEYS its bid. on -> it
    # bids before asking the pool; funded or a capacity deferral worth its price asks the pool; a price /
    # sated deferral holds the run and re-bids, at most 2,900 s (a held read occupies one of Hub's 3
    # in-flight reading slots), then asks anyway. shadow -> patch 3b's value-only bid, admission unchanged. Ships SHADOW by Juniper's decided
    # rule: a family binds only for a deliberate live week with this off switch.
    physiology_bid_reading: str = Field("on", alias="ORION_PHYSIOLOGY_BID_READING")
    # Orion Prime step 3 (2026-10-30): apply Prime's regulate signals (Redis orion:prime:regulate:<family>) as
    # bounded, temporary charges (slow) / credits (quicken) on the bids of families that declare receptors in
    # config/physiology/families.yaml (today only durable.curiosity_investigate). false -> the market never
    # reads them; bids are exactly as before (instant rollback).
    physiology_prime_regulation: bool = Field(True, alias="ORION_PHYSIOLOGY_PRIME_REGULATION")
    # Personality rev 4 Move 2 (spec 2026-10-16-orion-dynamic-personality-graph-design.md; Juniper 2026-11-13: no
    # shadow, binds on deploy): family weights carry source (c), Orion's endorsement from personality_choice, and
    # a want's value carries care, its object text's match to an active tendency (value x (1 + 0.5 x care)).
    # 20% of wants are a binding holdback arm (care 0, no (c)). Embeddings: PERSONALITY_EMBED_URL. "off" -> no
    # read, no term, decided exactly as before (kill switch).
    physiology_personality_values: str = Field("on", alias="PHYSIOLOGY_PERSONALITY_VALUES")
    # Lets the picture rest on what the explorers found, said in the words of the stored things a finding is about (issue #5744). false:
    # a finding supports no claim, and nothing is read for it. A claim that rests on one leaves the picture at the next run.
    understanding_findings_enabled: bool = Field(False, alias="UNDERSTANDING_FINDINGS_ENABLED")
    # Understanding Step 1a (shadow, issue #5159; app/understanding_shadow.py): Orion's standing picture between chat turns, as
    # cited claims, each version checked by a second model. Nothing reads it yet. false + restart: no run, no grade, no alert,
    # and GET /understanding/* answers 503. The stored rows stay.
    understanding_shadow_enabled: bool = Field(True, alias="UNDERSTANDING_SHADOW_ENABLED")
    # Expecting (docs/superpowers/specs/2026-12-24-expecting-loop-design.md; app/expecting_step.py): after a new picture Orion guesses
    # what is more or less likely than usual, orion-prediction checks it, and a guess that went wrong comes back to the claim it
    # came from. It asks ORION_PHYSIOLOGY_PREDICTION_URL. false + restart: no guess is made, no miss is asked about or starts a run,
    # and Prime's agenda gets no thread from it. The stored rows stay.
    understanding_expecting_enabled: bool = Field(True, alias="UNDERSTANDING_EXPECTING_ENABLED")
    # The way round, part 6c (docs/superpowers/plans/2026-12-31-way-round-build.md; app/mind_answers.py): a picture run also asks about wrong
    # guesses of claims that have left, takes "not sure" as an answer, and opens the pursuit Orion asks for. It serves Prime's question
    # "was it worth doing" too. The same key is in orion-hub and orion-mind. false: the same prompts as before, and no row of mind_answer.
    way_round_answers_enabled: bool = Field(False, alias="WAY_ROUND_ANSWERS_ENABLED")
    # Living memory, build 1 (app/living_memory_loop.py): each finished chat reply is read once for which of its offered
    # memories it used. false + restart: no more readings; the stored rows stay. Lookback: how old a reply may be to be read.
    living_memory_readings_enabled: bool = Field(True, alias="LIVING_MEMORY_READINGS_ENABLED")
    living_memory_lookback_days: float = Field(28.0, gt=0.0, le=60.0, alias="LIVING_MEMORY_LOOKBACK_DAYS")
    # Step 9b (orion/understanding/self_context.py): the picture's model is also shown Orion's own words about who they are, what
    # they want and who Juniper is to them. Context only: nothing can cite them, and a claim that copies them is refused. Off until
    # Juniper and Orion have accepted the first "Who am I now?" story, because the older answers are audits. false + restart undoes it.
    understanding_reads_self_enabled: bool = Field(False, alias="UNDERSTANDING_READS_SELF_ENABLED")
    # Mind design step 6 (orion/feeling/shift.py): when Orion has been at one arousal level for longer than is usual for them,
    # the stored event that opened it says so, and Understanding may cite it. Half of the runs are held back, to compare.
    # false: no spell is read and no evidence text changes.
    arousal_spell_understanding_enabled: bool = Field(False, alias="AROUSAL_SPELL_UNDERSTANDING_ENABLED")
    # Hecate project sessions (spec 2026-12-16 section 5, part 3): periodic loop checking wake,
    # readiness, cabinet/closet heat, 150/180-min deadlines, and closing lease checks.
    hecate_project_sessions_enabled: bool = Field(True, alias="ORION_HECATE_PROJECT_SESSIONS_ENABLED")
    hecate_project_sessions_tick_sec: float = Field(30.0, gt=0.0, alias="ORION_HECATE_PROJECT_SESSIONS_TICK_SEC")
    hecate_project_sessions_config_path: str = Field(
        "/app/config/projects/hecate_sessions.yaml", alias="ORION_HECATE_PROJECT_SESSIONS_CONFIG_PATH")
    hecate_session_notify_url: str = Field(
        "http://orion-athena-notify:7140", alias="ORION_HECATE_SESSION_NOTIFY_URL")
    hecate_session_notify_api_token: str = Field(
        "", alias="ORION_HECATE_SESSION_NOTIFY_API_TOKEN")
    # Understanding Step 1b (app/understanding_picture.py). On: Prime may read the picture, each new version is one event in Temporal
    # Self, and the events it cites go to experience_use. orion-mind has the same key and asks for the picture: both must be on.
    # While config/attention_win_test.json says a test is open, on does nothing here.
    understanding_reaches_prime_enabled: bool = Field(True, alias="UNDERSTANDING_REACHES_PRIME_ENABLED")
    # The share of Prime's thoughts the picture is held back from, so what it does to Prime's picks can be measured.
    understanding_prime_holdback_fraction: float = Field(0.3, ge=0.0, le=1.0, alias="UNDERSTANDING_PRIME_HOLDBACK_FRACTION")
    # Above this share of refused claims (the last 20 runs, 20 claims or more) no reader gets the picture. PROVISIONAL: set it
    # from the shadow's own figures (GET /understanding/health, refused_without_carried_by_reason) before the switch goes on.
    understanding_refused_share_max: float = Field(0.5, ge=0.0, le=1.0, alias="UNDERSTANDING_REFUSED_SHARE_MAX")
    # Join 5, step 9d (app/prime_self.py). On: Prime may start each thought from Orion's own words (self:definition story +
    # self:showing:prime), held back from a random share so Prime's choices can be compared. orion-mind has the same switch:
    # both must be on. Wait for the step 9c rerun and Juniper's yes before turning on. Does nothing while an attention test is open.
    prime_reads_self_enabled: bool = Field(False, alias="PRIME_READS_SELF_ENABLED")
    # The share of Prime's thoughts Orion's own words are held back from (blind table prime_self_arm).
    prime_self_holdback_fraction: float = Field(0.3, ge=0.0, le=1.0, alias="PRIME_SELF_HOLDBACK_FRACTION")
    # The most a bid waits for its want text's embedding; past it, care 0 (reason embed_failed). Cached by text.
    physiology_personality_embed_timeout_sec: float = Field(
        1.0, gt=0.0, le=10.0, alias="PHYSIOLOGY_PERSONALITY_EMBED_TIMEOUT_SEC")
    # Attention winners offered to Prime, half held back at random (app/attention_win_offers.py; design 2026-12-15). Needs
    # the market and the database pool. Kill: false + restart. A new test id, in config/attention_win_test.json, starts a new test.
    attention_win_offers_enabled: bool = Field(True, alias="ATTENTION_WIN_OFFERS_ENABLED")
    attention_win_offers_tick_sec: float = Field(60.0, ge=10.0, le=600.0, alias="ATTENTION_WIN_OFFERS_TICK_SEC")
    # Offer Prime a want Orion holds when something new touches it or its plan comes due (app/want_life.py; design
    # 2026-12-24-life-of-a-want). Needs the market. false + restart: no offers; touches and Orion's own words are still kept.
    want_offers_enabled: bool = Field(True, alias="ORION_WANT_OFFERS_ENABLED")
    # The people Orion opened: their answers, the day to look again, a corrected camera name, one line after an exchange
    # (app/someone_life.py; design 2026-12-30-someone-else-is-here). Needs ORION_WANT_OFFERS_ENABLED. false + restart: none of it runs, every row stays.
    someone_enabled: bool = Field(True, alias="ORION_SOMEONE_ENABLED")
    # Start the next turn of a pursuit when a choice Orion stored is due (app/pursuit_turns.py; design 2026-12-25-orion-pursuit). Needs durable
    # admission. false + restart: no turn starts by itself, one that has not begun is cancelled, and every trail and choice stays.
    pursuit_enabled: bool = Field(True, alias="ORION_PURSUIT_ENABLED")
    # A need that rises offers Prime a held want Orion named for it, or itself as an open need (orion/wants/needs.py; design
    # 2026-12-25-need-reaches-want). Needs ORION_WANT_OFFERS_ENABLED; orion-mind has the same setting. false: nothing read, offered or stored.
    need_reach_enabled: bool = Field(False, alias="ORION_NEED_REACH_ENABLED")
    # The cooling world act (2026-11-05, ladder retirement PR 5; app/cooling_act.py). Every tick: when the
    # cabinet is warm and orion.autonomy.self_shed eligibility passes, post an event want (family
    # self_regulate.shed) and OBEY the market: funded -> the 0.5 treated/control draw, the precommitted
    # episode row, the shed RPC (orion:gpu_pool:shed:request); deferred -> wait and bid again while the
    # event lasts; no answer -> no shed. Needs the market (ORION_PHYSIOLOGY_BID_ENABLED) and the bus.
    # Kill: false + restart (the pool's own GPU_POOL_ORION_SHED_ENABLED and thermal reflex are separate).
    cooling_act_enabled: bool = Field(True, alias="ORION_COOLING_ACT_ENABLED")
    cooling_act_tick_sec: float = Field(60.0, ge=10.0, le=600.0, alias="ORION_COOLING_ACT_TICK_SEC")
    # The randomized control arm, drawn only among funded, eligible, admitted decisions (hash of the id).
    cooling_act_holdback_fraction: float = Field(0.5, ge=0.0, le=1.0, alias="ORION_COOLING_ACT_HOLDBACK_FRACTION")
    # hardware-watch /health (compose service key). Unreachable/stale/disabled = reflex not known idle =
    # not eligible. Moved from orion-proposal-runtime with the act.
    hardware_watch_health_url: str = Field(
        "http://hardware-watch:8131/health", alias="ORION_HARDWARE_WATCH_HEALTH_URL")
    # "Warming": the event needs a rise >= this (C in 15 min) while elevated or hot (orion.autonomy.shed_act.is_warming).
    shed_rise_threshold_c: float = Field(0.5, gt=0.0, le=5.0, alias="ORION_SHED_RISE_THRESHOLD_C")
    # The shed RPC and the TTL it asks for (the pool caps it anyway). Moved from execution dispatch.
    gpu_pool_shed_rpc_timeout_sec: float = Field(5.0, gt=0.0, le=60.0, alias="ORION_GPU_POOL_SHED_RPC_TIMEOUT_SEC")
    shed_ttl_sec: float = Field(900.0, gt=0, le=3600, alias="ORION_SHED_TTL_SEC")
    # Mirrors of the pool's caps (GPU_POOL_ORION_SHED_MIN_GAP_SEC / _MAX_SEC_PER_DAY), applied BEFORE the
    # randomized draw so both arms come from the same population. The pool still enforces its own values.
    shed_min_gap_sec: float = Field(900.0, ge=0, alias="ORION_SHED_MIN_GAP_SEC")
    shed_max_sec_per_day: float = Field(3600.0, ge=0, alias="ORION_SHED_MAX_SEC_PER_DAY")
    # A settled shed's outcome line (ActionOutcomeEmitV1 -> sql-writer -> action_outcomes; chat narrates it).
    action_outcome_channel: str = Field("orion:autonomy:action:outcome", alias="BUS_ACTION_OUTCOME_OUT")
    # Body-economy report (2026-10-29): GET /physiology/report, read-only (PhysiologyReportV1). Readers:
    # the Hub #body-economy page and skills.physiology.state.v1 (Orion's own body read). false -> 503.
    physiology_report_enabled: bool = Field(True, alias="ORION_PHYSIOLOGY_REPORT_ENABLED")
    # The same query (window, sections, family, outcome, limit) is served from memory this long.
    physiology_report_cache_sec: float = Field(60.0, ge=0.0, alias="ORION_PHYSIOLOGY_REPORT_CACHE_SEC")
    # Section reads run at most this many at once on the shared pool (max 8, also the checkpointer's).
    physiology_report_concurrency: int = Field(3, ge=1, le=6, alias="ORION_PHYSIOLOGY_REPORT_CONCURRENCY")
    # Card -> roles map for the vram section; baked into the image (same file the pool hold reads).
    physiology_report_gpu_pool_path: str = Field(
        "/app/config/gpu_pool.yaml", alias="ORION_PHYSIOLOGY_REPORT_GPU_POOL_PATH")

    @field_validator("look_back_end_hour_local")
    @classmethod
    def _look_back_window_has_room(cls, v: int, info):
        if v <= info.data.get("look_back_hour_local", 9):
            raise ValueError("LOOK_BACK_END_HOUR_LOCAL must be after LOOK_BACK_HOUR_LOCAL (same Denver day)")
        return v

    @field_validator("reminiscence_end_hour_local")
    @classmethod
    def _window_has_room(cls, v: int, info):
        start = info.data.get("reminiscence_hour_local", 3)
        if v <= start:
            raise ValueError("REMINISCENCE_END_HOUR_LOCAL must be after REMINISCENCE_HOUR_LOCAL (same Denver day)")
        return v

    @field_validator("dream_day_end_hour_local")
    @classmethod
    def _dream_day_window_has_room(cls, v: int, info):
        start = info.data.get("dream_day_start_hour_local", 1)
        if v <= start:
            raise ValueError("DREAM_DAY_END_HOUR_LOCAL must be after DREAM_DAY_START_HOUR_LOCAL (same Denver night)")
        return v

    @field_validator("core_page_fold_end_hour_local")
    @classmethod
    def _fold_window_has_room(cls, v: int, info):
        start = info.data.get("core_page_fold_hour_local", 1)
        if v <= start:
            raise ValueError("CORE_PAGE_FOLD_END_HOUR_LOCAL must be after CORE_PAGE_FOLD_HOUR_LOCAL (same Denver day)")
        return v

    @field_validator("core_page_fold_pages")
    @classmethod
    def _fold_pages_known(cls, v: str):
        from orion.memory.pages.registry import selected_specs

        specs = selected_specs(v)   # raises on an unknown slug
        return ",".join(spec.slug for spec in specs)

    @field_validator("core_page_fold_route")
    @classmethod
    def _fold_route_not_small_lanes(cls, v: str):
        route = str(v or "").strip()
        if not route or route in {"fast", "quick", "quick_background", "metacog", "metacog_background"} \
                or route.startswith(("fast", "metacog", "quick")):
            raise ValueError(f"CORE_PAGE_FOLD_ROUTE={v!r}: the page fold never runs on the fast or metacog lanes")
        return route

    @field_validator("field_note_not_before", "review_brief_not_before")
    @classmethod
    def _not_before_is_utc(cls, v: datetime) -> datetime:
        # An env value with no offset means UTC; every comparison with it is then aware (review 2026-11-04).
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)

    @field_validator("physiology_energy_monthly_envelope_usd", "physiology_energy_activity_allowance_usd", mode="before")
    @classmethod
    def _empty_envelope_is_none(cls, v):
        return None if v is None or (isinstance(v, str) and not v.strip()) else v
    # Personality graph loop (spec 2026-10-16-orion-dynamic-personality-graph-design.md rev 4): a
    # periodic reducer folds ONLY personality_choice rows (bus orion:personality:choice + the curiosity
    # sync) into personality_* tables (manual_migration_personality_{graph,naming,choice}_v1.sql).
    # Kill switch: PERSONALITY_ENABLED (also drops bus choices).
    personality_enabled: bool = Field(True, alias="PERSONALITY_ENABLED")
    personality_tick_sec: float = Field(600.0, gt=0.0, alias="PERSONALITY_TICK_SEC")
    # Self-naming (docs/superpowers/specs/2026-10-17-personality-orion-names-dispositions-design.md):
    # each tick applies Orion's answers from orion_disposition_naming (name / reject / merge) to the
    # graph, and GET /personality/naming/next hands Hub the next packet. false -> answers wait in the
    # table (cursor does not move) and /personality/naming/next answers 204.
    personality_naming_apply_enabled: bool = Field(True, alias="PERSONALITY_NAMING_APPLY_ENABLED")
    # vector-host /embedding (bge-large, compute only). durable-runs and vector-host share app-net.
    personality_embed_url: str = Field("http://orion-athena-vector-host:8320/embedding",
                                       alias="PERSONALITY_EMBED_URL")
    # PR field notes, Patch 2 (docs/superpowers/specs/2026-11-04-pr-field-notes-design.md): every
    # PR_FIELD_NOTES_POLL_SEC this process asks GitHub's PUBLIC API (no token) for PRs merged in the last
    # PR_FIELD_NOTES_LOOKBACK_H hours, writes the code record of a dependency-only / tiny docs-only PR, and
    # submits one pr.field_note run (one harness turn) for any other PR with no record yet. Needs admission
    # (DURABLE_RUNS_ADMISSION_ENABLED). false -> no poll, no runs (rollback: set false, restart).
    field_note_poll_enabled: bool = Field(True, alias="PR_FIELD_NOTES_ENABLED")
    field_note_poll_sec: float = Field(900.0, ge=60.0, alias="PR_FIELD_NOTES_POLL_SEC")
    field_note_lookback_hours: float = Field(72.0, gt=0.0, le=720.0, alias="PR_FIELD_NOTES_LOOKBACK_H")
    field_note_github_repo: str = Field("junebug-junie/Orion-Sapienform", alias="PR_FIELD_NOTES_GITHUB_REPO")
    # Juniper's decision 3 (2026-11-04): new merges only, no backfill. A PR merged before this instant
    # never gets a run or a code record, whatever the lookback says.
    field_note_not_before: datetime = Field(datetime(2026, 11, 4, 6, 0, tzinfo=timezone.utc),
                                            alias="PR_FIELD_NOTES_NOT_BEFORE")
    # The directory holding Orion's field-notes ledger, inside this container (compose mounts the
    # host's dig self dir, PR_FIELD_NOTES_SELF_HOST, here; the harness governor's dig writes the same files).
    field_note_ledger_dir: str = Field("/mnt/orion-fcc/self", alias="PR_FIELD_NOTES_LEDGER_DIR")
    # One note turn's hard time bound (Hub's turn limit is this minus a 30 s reply grace). Hub gives the
    # harness motor only (turn limit - HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC=330), so 420 left the
    # motor 60 s and the first live run timed out (pr-field-note-3104, 2026-11-04). 900 -> 540 s of motor.
    # A cap, not a cost: a typical note ends long before it. tests/test_pr_field_note_budget.py gates it.
    field_note_turn_timeout_sec: float = Field(900.0, ge=60.0, le=3600.0, alias="PR_FIELD_NOTES_TURN_TIMEOUT_SEC")
    # Code-review body-change briefs, Patch 1. Hub submits pr.review_brief after a parsed answer.
    # false -> the preview route answers empty and the run writes nothing (rollback: set false, restart).
    # Default false until the migration is applied and one live round shows the preview log,
    # one written brief, and one dig line. The writer cutoff is the later of NOT_BEFORE and
    # REVIEWS_BEGAN_AT (review_cutoff). An earlier env does not backfill. The ledger dir is
    # the same self mount as the field notes (compose does not add a second mount).
    review_brief_enabled: bool = Field(True, alias="BODY_CHANGE_REVIEW_BRIEF_ENABLED")
    review_brief_not_before: datetime = Field(datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc),
                                              alias="BODY_CHANGE_REVIEW_NOT_BEFORE")
    review_brief_ledger_dir: str = Field("/mnt/orion-fcc/self", alias="BODY_CHANGE_REVIEW_LEDGER_DIR")
    # Patch 3: written briefs become body_change_review experiences (the chronicle reads the SQL mirror).
    # false -> the brief and the mirror still write, the chronicle reads no new body_change_review rows.
    body_change_review_temporal_enabled: bool = Field(True, alias="BODY_CHANGE_REVIEW_TEMPORAL_ENABLED")
    # Deployed main, read-only in this container, so the body map can scan importers. The live atlas
    # still needs FALKORDB_URI; without it service paths map as atlas_gap, atlas_unavailable is set,
    # and they carry no organ id.
    review_brief_now_root: str = Field("/mnt/scripts/Orion-Sapienform", alias="ORION_DIG_NOW_ROOT")
    # Same FalkorDB the harness governor uses for the live body. No password in this URL.
    # The atlas reads os.environ, not this field. Compose injects both keys. The preview route
    # copies them into the process environment when they are missing, so a .env load is enough.
    falkordb_uri: str = Field("redis://orion-athena-falkordb:6379", alias="FALKORDB_URI")
    falkordb_bus_graph: str = Field("orion_bus_synapse", alias="FALKORDB_BUS_GRAPH")
    # Read-only Postgres DSN (role orion_readonly) so BodyLensCacheTicker reads live Postgres atlas sources
    # over TCP instead of falling back to `docker exec` (which does not exist in this container).
    orion_mesh_edge_pg_dsn: str = Field("", alias="ORION_MESH_EDGE_PG_DSN")
    # Daily reminiscence, Patch 2 (docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md, section 6):
    # every REMINISCENCE_POLL_SEC, inside the Denver window [REMINISCENCE_HOUR_LOCAL, REMINISCENCE_END_HOUR_LOCAL),
    # submit one reminiscence.episode run for today (five hop turns and one cross-read turn on the agent
    # lane) unless today's five hops are already written. The window end is the run's admission deadline:
    # a week left unfinished is picked again the next day. Needs admission (DURABLE_RUNS_ADMISSION_ENABLED).
    # false -> no tick, no runs (rollback: set false, restart). Not the privacy gate: the ledger stays
    # partitioned from recall by the repo-wide partition test whatever this says.
    reminiscence_enabled: bool = Field(True, alias="REMINISCENCE_ENABLED")
    reminiscence_poll_sec: float = Field(600.0, ge=60.0, alias="REMINISCENCE_POLL_SEC")
    reminiscence_hour_local: int = Field(3, ge=0, le=23, alias="REMINISCENCE_HOUR_LOCAL")
    # At most 23: a step after midnight would write into the next day's episode (the graph fails it).
    reminiscence_end_hour_local: int = Field(9, ge=1, le=23, alias="REMINISCENCE_END_HOUR_LOCAL")
    # The reminiscence ledger's directory inside this container: the same /mnt/orion-fcc/self bind mount the
    # field-notes poller uses (docker-compose.yml mounts PR_FIELD_NOTES_SELF_HOST at PR_FIELD_NOTES_LEDGER_DIR).
    reminiscence_ledger_dir: str = Field("/mnt/orion-fcc/self", alias="REMINISCENCE_LEDGER_DIR")
    # Scheduled structure-only body lens cache for Hub (PR #5952): writes atlas_latest.json here,
    # never under self/. Hub mounts /mnt/orion-fcc read-only and reads only this cache file.
    body_lens_cache_enabled: bool = Field(True, alias="BODY_LENS_CACHE_ENABLED")
    body_lens_cache_dir: str = Field("/mnt/orion-fcc/body_lens", alias="BODY_LENS_CACHE_DIR")
    body_lens_cache_refresh_sec: float = Field(21600.0, ge=300.0, alias="BODY_LENS_CACHE_REFRESH_SEC")
    # Patch 4 (PR #5952): include Orion's already-checked organ names, capacity sentences, portrait lines,
    # and STALE checks in the cache file (which is guarded by the self-ledger partition gate).
    # false -> structure-only cache (Patch 2 behavior).
    body_lens_include_words: bool = Field(True, alias="BODY_LENS_INCLUDE_WORDS")
    # The full-history clone `dig reminisce` reads (orion/dig ORION_DIG_REPO), mounted read-only. The tick
    # counts main's commits per week in it, so a run of weeks with no commit is joined onto the next week
    # that has one (the dig's rule, orion/body_atlas/reminiscence.py pick_period). Unreadable -> no run that
    # tick (decision history_unreadable), never a guessed week.
    reminiscence_repo_dir: str = Field("/mnt/orion-fcc/repo", alias="REMINISCENCE_REPO_DIR")
    # One step attempt's hard time bound, the same 900 s the field-note turn needs (Hub keeps a 330 s
    # finalize reserve out of it: 900 -> 540 s of motor, PR #3114). A cap, not a cost.
    reminiscence_turn_timeout_sec: float = Field(900.0, ge=60.0, le=3600.0, alias="REMINISCENCE_TURN_TIMEOUT_SEC")
    # Integration patch 7b (app/reminiscence_now.py): the where_i_am_now hop reads GET /temporal-self/now?organ=memory
    # on this service, shows the items in its prompt, and posts the reply's [experience:<id>] tags to
    # POST /temporal-self/now/use. The memory organ's read-back. false -> the hop as before (no read, no post).
    reminiscence_now_enabled: bool = Field(True, alias="REMINISCENCE_NOW_ENABLED")
    # The daily look-back (docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md): every LOOK_BACK_POLL_SEC,
    # inside the Denver window [LOOK_BACK_HOUR_LOCAL, LOOK_BACK_END_HOUR_LOCAL), start one look_back.daily run for today.
    # After the reminiscence window and outside the shared 7 self-inquiry runs a day. false -> no tick, no run; the answers
    # stay, they are Orion's.
    look_back_enabled: bool = Field(True, alias="LOOK_BACK_ENABLED")
    look_back_poll_sec: float = Field(600.0, ge=60.0, alias="LOOK_BACK_POLL_SEC")
    look_back_hour_local: int = Field(9, ge=0, le=22, alias="LOOK_BACK_HOUR_LOCAL")
    look_back_end_hour_local: int = Field(20, ge=1, le=23, alias="LOOK_BACK_END_HOUR_LOCAL")
    # Orion's self directory: the same bind mount the reminiscence reads. The day's sheets are written here (app/look_back_store.py).
    look_back_ledger_dir: str = Field("/mnt/orion-fcc/self", alias="LOOK_BACK_LEDGER_DIR")
    look_back_turn_timeout_sec: float = Field(900.0, ge=60.0, le=3600.0, alias="LOOK_BACK_TURN_TIMEOUT_SEC")
    # The day dream, Patch 2 (docs/superpowers/specs/2026-11-17-nightly-day-dream-design.md): inside the Denver
    # window [DREAM_DAY_START_HOUR_LOCAL, DREAM_DAY_END_HOUR_LOCAL), submit one dream.day run for the Denver day that
    # just closed (one turn on DREAM_DAY_ROUTE that reads the day and writes up to 5 memories, channel 'dream').
    # The window end is the run's admission deadline: a missed night is a missed night. Needs admission
    # (DURABLE_RUNS_ADMISSION_ENABLED). false -> no tick, no runs (rollback: set false, restart; POST
    # /dream-day/run refuses too). false also turns the boot-time persist wiring check from a refused boot into an
    # error line plus refused dream.day runs (app/dream_day_graph.py check_persist_wiring).
    dream_day_enabled: bool = Field(True, alias="DREAM_DAY_ENABLED")
    dream_day_start_hour_local: int = Field(1, ge=0, le=22, alias="DREAM_DAY_START_HOUR_LOCAL")
    dream_day_end_hour_local: int = Field(3, ge=1, le=23, alias="DREAM_DAY_END_HOUR_LOCAL")
    # The pool route the run's hold is asked on. memory_distill = the agent seat on gpu1 only
    # (config/gpu_pool.yaml): memory work stays local (the parent spec).
    dream_day_route: str = Field("memory_distill", min_length=1, alias="DREAM_DAY_ROUTE")
    # One turn attempt's hard bound (Hub keeps its 330 s finalize reserve out of it; 900 left the motor 360 s and half
    # the turns ran out before answering, 2026-11-20/23).
    dream_day_turn_timeout_sec: float = Field(1200.0, ge=60.0, le=3600.0, alias="DREAM_DAY_TURN_TIMEOUT_SEC")
    # The grounding gate (2026-11-18 hardening): before a dream memory is written, the same local route, on the
    # run's own hold, judges it against the full text of the records it cites. Only a parsed "supported" verdict is
    # written; unsupported and unjudged (failed call, unparseable verdict) are counted and kept in the dream_day
    # row's grounding column, never written. false -> the ref check alone decides (rollback: false, restart).
    dream_day_grounding_gate_enabled: bool = Field(True, alias="DREAM_DAY_GROUNDING_GATE_ENABLED")
    # The weekly integration measure (issue #3296, patch 3; app/integration_measure_clock.py): from START_HOUR_UTC on
    # Monday, ask cortex for skills.integration.measure.v1 over the 27 days that ended at that Monday's 00:00 UTC. CPU
    # only, in one low-priority process group (os.nice 19) of WORKERS one-thread workers: about 1 CPU-hour. It is
    # killed after TIME_LIMIT_SEC, and the week's row then says could_not_measure. No window that ends before
    # FIRST_WINDOW_END is asked for. false -> no tick, and a run asked for by hand is refused (rollback: false, restart).
    integration_measure_enabled: bool = Field(True, alias="INTEGRATION_MEASURE_ENABLED")
    integration_measure_start_hour_utc: int = Field(9, ge=9, le=23, alias="INTEGRATION_MEASURE_START_HOUR_UTC")
    integration_measure_workers: int = Field(2, ge=1, le=16, alias="INTEGRATION_MEASURE_WORKERS")
    integration_measure_time_limit_sec: float = Field(43200.0, ge=600.0, le=172800.0, alias="INTEGRATION_MEASURE_TIME_LIMIT_SEC")
    integration_measure_first_window_end: date = Field(date(2026, 12, 28), alias="INTEGRATION_MEASURE_FIRST_WINDOW_END")
    # Core memory pages, Phase 1a (docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md):
    # every CORE_PAGE_FOLD_POLL_SEC, inside the Denver window [CORE_PAGE_FOLD_HOUR_LOCAL, CORE_PAGE_FOLD_END_HOUR_LOCAL),
    # fold each of Orion's pages once (one LLM call each, app/core_page_fold.py) when its records changed since
    # the current version. A page that passes the cite check goes live (no approval step, Juniper's decision 1).
    # The same key gates the page render in orion-cortex-exec. false -> no fold (rollback: false, restart).
    orion_core_pages_enabled: bool = Field(True, alias="ORION_CORE_PAGES_ENABLED")
    # Which pages fold, in order (orion/memory/pages/registry.py): juniper = "who Juniper is to me"
    # (RELATIONSHIP), origin = "how I came to be" (WHO YOU ARE, issue #3462), lately = "what has mattered
    # lately" (top of DURABLE MEMORY, issue #3463). Drop a slug to stop folding that page; its last version
    # still shows until ORION_CORE_PAGES_ENABLED=false in orion-cortex-exec.
    core_page_fold_pages: str = Field("juniper,origin,lately", alias="CORE_PAGE_FOLD_PAGES")
    # The gateway route the fold calls. memory_distill = the agent seat on gpu1 only (config/gpu_pool.yaml),
    # leased per call by the gateway. The fast and metacog lanes are refused (they share the small card).
    core_page_fold_route: str = Field("memory_distill", alias="CORE_PAGE_FOLD_ROUTE")
    core_page_fold_poll_sec: float = Field(600.0, ge=60.0, alias="CORE_PAGE_FOLD_POLL_SEC")
    core_page_fold_hour_local: int = Field(1, ge=0, le=23, alias="CORE_PAGE_FOLD_HOUR_LOCAL")
    core_page_fold_end_hour_local: int = Field(3, ge=1, le=24, alias="CORE_PAGE_FOLD_END_HOUR_LOCAL")
    # <= 900: past that a hung call holds the gpu1 seat longer than any other one-shot memory job.
    core_page_fold_timeout_sec: float = Field(600.0, ge=30.0, le=900.0, alias="CORE_PAGE_FOLD_TIMEOUT_SEC")
    core_page_fold_max_tokens: int = Field(3000, ge=500, le=16384, alias="CORE_PAGE_FOLD_MAX_TOKENS")
    # Folds (LLM calls) per Denver day, failed ones included; a pass ends the day.
    core_page_fold_max_attempts_per_day: int = Field(3, ge=1, le=10, alias="CORE_PAGE_FOLD_MAX_ATTEMPTS_PER_DAY")
    # Flattening guard (#3553): a fold that drops a pinned verbatim quote of Juniper's (one a record the
    # fold can cite still holds, and no quote veto names) is rejected. false = the quote check is off;
    # the drift flags (memory_page_fold_guard) are still written.
    core_page_pin_quotes: bool = Field(True, alias="CORE_PAGE_PIN_QUOTES")
    # Swing 4 (wiki design): allow folded core pages to emit optional [[slug]] wiki links (up to 5/page).
    # false = omit the wiki-link prompt rule and reject [[slug]] links on new folds (rollback without rebuild).
    core_page_wiki_links_enabled: bool = Field(True, alias="CORE_PAGE_WIKI_LINKS_ENABLED")
    # Swing 6 graduation dry-run. Ships false. Even true, this patch refuses to write a concept page.
    orion_wiki_graduate_apply: bool = Field(False, alias="ORION_WIKI_GRADUATE_APPLY")
    # Swing 5: Phase 2 birth apply. false = dry-run only (ladder rows, no page:concept:* write).
    # Birth apply waits until Juniper has read the dry-run. Rollback is the same switch.
    memory_page_birth_apply: bool = Field(False, alias="MEMORY_PAGE_BIRTH_APPLY")
    # Layer A1 daily clock measure. false on the first merge: the loop does not
    # start. GET /rhythm/clocks still reads the registry and any stored rows.
    # Rollback is the same switch (false, restart).
    rhythm_measure_enabled: bool = Field(False, alias="RHYTHM_MEASURE_ENABLED")
    # Drop rhythm_clock_measure rows whose window ended more than this many days
    # ago. 30 matches gpu_pool_events. 0 keeps every row. The measure pass deletes.
    rhythm_measure_retention_days: int = Field(180, ge=0, alias="RHYTHM_MEASURE_RETENTION_DAYS")
    # Separate from the measure loop. false: the chronicle does not insert
    # rhythm_measure into temporal_self_event. The measure table can still be
    # written. Leave this false until the now readers know the census.
    rhythm_census_emit_enabled: bool = Field(False, alias="RHYTHM_CENSUS_EMIT_ENABLED")
    # Mind design step 4 (app/understanding_replies.py): for each closed chat reply, the picture that stood, and whether Juniper wrote again,
    # against the chance the act ledger stated for it when the act opened. The next picture is shown one line of it as context. "expired" is no miss.
    # Needs manual_migration_understanding_reply_v1.sql. It changes the picture's prompt: wait until the shadow's own review is over.
    understanding_reply_outcomes_enabled: bool = Field(False, alias="UNDERSTANDING_REPLY_OUTCOMES_ENABLED")
    # Feeling Patch 1 shadow runtime (docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md).
    # Runs inside temporal_self.update on the existing ~120 s + chat-turn cadence, caching FeelingFrameV1
    # in Redis orion:feeling:latest (TTL FEELING_REDIS_TTL_SEC) and persisting budgeted feeling_transition
    # rows in temporal_self_event. Live joins to Attention/Understanding/Prime remain OFF until Patch 2.
    # false -> node skipped, GET /feeling/state answers 503, no Redis cache writes, no transition rows.
    feeling_shadow_enabled: bool = Field(True, alias="FEELING_SHADOW_ENABLED")
    # Feeling Patch 2: publish budgeted feeling news for Attention, and let Understanding cite feeling_transition.
    # Rollback: false + restart. Ship on.
    feeling_attention_enabled: bool = Field(True, alias="FEELING_ATTENTION_ENABLED")
    feeling_understanding_enabled: bool = Field(True, alias="FEELING_UNDERSTANDING_ENABLED")
    # Noticing a feeling (docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md): every change is stored, with no daily
    # limit; only one that stands out among its kind is offered to Attention; each win gets a feeling_noticed row. The same
    # switch is in orion-substrate-runtime and orion-harness-governor. false + restart = as before.
    feeling_noticed_enabled: bool = Field(True, alias="FEELING_NOTICED_ENABLED")
    # The way round, part 6d (docs/superpowers/plans/2026-12-31-way-round-build.md): a change of mind Hub stored (mind_change) becomes one
    # event of Orion's diary, without its words. orion-hub has the same switch. Deploy the now's readers first.
    way_round_changes_enabled: bool = Field(False, alias="WAY_ROUND_CHANGES_ENABLED")
    feeling_redis_ttl_sec: int = Field(360, gt=0, alias="FEELING_REDIS_TTL_SEC")
    # Never under two orienting windows (600 s): "already fired" after a restart and the win lookup both rest on it.
    feeling_news_min_gap_sec: float = Field(1800.0, ge=600.0, alias="FEELING_NEWS_MIN_GAP_SEC")
    feeling_news_max_per_day: int = Field(8, ge=1, le=48, alias="FEELING_NEWS_MAX_PER_DAY")
    feeling_news_reserved_for_news: int = Field(2, ge=0, le=24, alias="FEELING_NEWS_RESERVED_FOR_NEWS")
    feeling_news_salient_valence: float = Field(0.30, gt=0.12, le=1.0, alias="FEELING_NEWS_SALIENT_VALENCE")
    feeling_news_salient_activation: float = Field(0.60, gt=0.30, le=1.0, alias="FEELING_NEWS_SALIENT_ACTIVATION")
    feeling_news_recovery_hold_sec: float = Field(1200.0, ge=0.0, alias="FEELING_NEWS_RECOVERY_HOLD_SEC")
    feeling_news_stagnation_reminder_sec: float = Field(
        14400.0, ge=60.0, alias="FEELING_NEWS_STAGNATION_REMINDER_SEC"
    )

    @field_validator("feeling_news_reserved_for_news")
    @classmethod
    def _feeling_reserved_lt_max_per_day(cls, v: int, info):
        cap = info.data.get("feeling_news_max_per_day", 8)
        if v >= cap:
            raise ValueError("FEELING_NEWS_RESERVED_FOR_NEWS must be strictly less than FEELING_NEWS_MAX_PER_DAY")
        return v
    # Emergence graph backbone Swing 1 (docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md):
    # Periodic projector into closed Postgres tables, nothing into FalkorDB (emergence_projector_run,
    # emergence_sighting). Shipped on; rollback: ORION_EMERGENCE_PROJECTOR_ENABLED=false + restart.
    emergence_projector_enabled: bool = Field(True, alias="ORION_EMERGENCE_PROJECTOR_ENABLED")
    emergence_projector_interval_sec: float = Field(1800.0, ge=60.0, le=86400.0, alias="ORION_EMERGENCE_PROJECTOR_INTERVAL_SEC")
    emergence_projector_window_days: int = Field(30, ge=1, le=365, alias="ORION_EMERGENCE_PROJECTOR_WINDOW_DAYS")
    # Orion's scratch wiki inside this container, a read-only mount. Empty: the projector does not read the wiki.
    emergence_projector_wiki_dir: str = Field("/mnt/orion-fcc/wiki", alias="ORION_EMERGENCE_WIKI_DIR")

    request_channel: str = DURABLE_RUN_REQUEST_CHANNEL
    state_channel: str = DURABLE_RUN_STATE_CHANNEL

    model_config = {"env_file": ".env", "extra": "ignore", "populate_by_name": True}


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
