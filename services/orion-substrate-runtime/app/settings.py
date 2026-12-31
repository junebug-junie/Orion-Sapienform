from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    project: str = Field("orion-athena", alias="PROJECT")
    service_name: str = Field("orion-substrate-runtime", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")

    postgres_uri: str = Field(..., alias="POSTGRES_URI")
    orion_bus_url: str = Field("redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health). See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")

    enable_biometrics_node_reducer: bool = Field(True, alias="ENABLE_BIOMETRICS_NODE_REDUCER")
    enable_biometrics_pressure_organ: bool = Field(True, alias="ENABLE_BIOMETRICS_PRESSURE_ORGAN")
    enable_node_pressure_reducer: bool = Field(True, alias="ENABLE_NODE_PRESSURE_REDUCER")
    enable_execution_trajectory_reducer: bool = Field(
        True,
        alias="ENABLE_EXECUTION_TRAJECTORY_REDUCER",
    )
    # Caps on active_execution_trajectory.runs (LRU by last_updated_at). Only the
    # freshest ~120s of runs are ever consumed downstream (orion-spark-introspector).
    execution_trajectory_max_runs: int = Field(2000, alias="EXECUTION_TRAJECTORY_MAX_RUNS")
    execution_trajectory_max_age_sec: int = Field(
        86400, alias="EXECUTION_TRAJECTORY_MAX_AGE_SEC"
    )
    enable_transport_bus_reducer: bool = Field(
        False,
        alias="ENABLE_TRANSPORT_BUS_REDUCER",
    )
    enable_chat_grammar_reducer: bool = Field(True, alias="ENABLE_CHAT_GRAMMAR_REDUCER")
    chat_grammar_batch_limit: int = Field(100, alias="CHAT_GRAMMAR_BATCH_LIMIT")
    enable_route_grammar_reducer: bool = Field(True, alias="ENABLE_ROUTE_GRAMMAR_REDUCER")
    route_grammar_batch_limit: int = Field(100, alias="ROUTE_GRAMMAR_BATCH_LIMIT")
    # llm_inference lane (orion-llm-gateway reporting on its own calls, trace
    # prefix llm_gateway.inference:). Off by default: needs
    # services/orion-sql-db/manual_migration_llm_inference_substrate_loop.sql first.
    enable_llm_inference_reducer: bool = Field(False, alias="ENABLE_LLM_INFERENCE_REDUCER")
    llm_inference_grammar_batch_limit: int = Field(200, alias="LLM_INFERENCE_GRAMMAR_BATCH_LIMIT")
    # storage_write lane (orion-sql-writer reporting on its own writes, trace
    # prefix sql_writer.storage:). Off in code: needs
    # services/orion-sql-db/manual_migration_storage_write_substrate_loop.sql first.
    enable_storage_write_reducer: bool = Field(False, alias="ENABLE_STORAGE_WRITE_REDUCER")
    storage_write_grammar_batch_limit: int = Field(200, alias="STORAGE_WRITE_GRAMMAR_BATCH_LIMIT")
    # vision_organ lane (orion-vision-frame-router reporting on the eye, trace
    # prefix vision.organ:). Off in code: needs
    # services/orion-sql-db/manual_migration_vision_organ_substrate_loop.sql first.
    # Successor of the retired SUBSTRATE_VISION_CHANNEL_TICK_* artifact tick.
    enable_vision_organ_reducer: bool = Field(False, alias="ENABLE_VISION_ORGAN_REDUCER")
    vision_organ_grammar_batch_limit: int = Field(200, alias="VISION_ORGAN_GRAMMAR_BATCH_LIMIT")
    # No router window for this long -> capability:vision staleness 1.0 on a
    # clock. 3x the router's 60 s window: one late window is not an outage.
    vision_organ_silence_sec: float = Field(180.0, alias="VISION_ORGAN_SILENCE_SEC")
    transport_substrate_maturity: str = Field(
        "trace_only",
        alias="TRANSPORT_SUBSTRATE_MATURITY",
    )
    biometrics_node_stale_after_sec: int = Field(180, alias="BIOMETRICS_NODE_STALE_AFTER_SEC")
    biometrics_pressure_min_confidence: float = Field(0.60, alias="BIOMETRICS_PRESSURE_MIN_CONFIDENCE")
    # Kill switch: an expected-offline node that went stale is judged by Rule A
    # (suppression) only; its frozen pressure_hints no longer re-add strain via
    # Rules C/D/E (orion/substrate/biometrics_loop/pressure_organ.py).
    biometrics_offline_frozen_hint_guard: bool = Field(
        True, alias="BIOMETRICS_OFFLINE_FROZEN_HINT_GUARD"
    )
    node_catalog_path: str = Field(
        "config/biometrics/node_catalog.yaml",
        alias="NODE_CATALOG_PATH",
    )
    grammar_poll_interval_sec: float = Field(5.0, alias="GRAMMAR_POLL_INTERVAL_SEC")
    # Default ON since 2026-10-06: this tick is the only writer of activation
    # decay (the Hub's second decay scheduler was removed), so with it off
    # nothing decays at all.
    enable_dynamics_tick: bool = Field(True, alias="SUBSTRATE_DYNAMICS_TICK_ENABLED")
    dynamics_tick_interval_sec: float = Field(30.0, alias="SUBSTRATE_DYNAMICS_TICK_INTERVAL_SEC")
    # The loop stops waiting for a tick after this long and starts the next one
    # (issue #5004). The longest gap between completed ticks was 746 s (2026-12-14),
    # so that tick took at most ~716 s after the 30 s wait.
    dynamics_tick_timeout_sec: float = Field(
        1800.0, gt=0, alias="SUBSTRATE_DYNAMICS_TICK_TIMEOUT_SEC"
    )
    # Limits on one FalkorDB read/connect by the shared graph store. The slowest
    # logged query took under 1 s on 2026-12-15.
    falkor_socket_timeout_sec: float = Field(
        30.0, gt=0, alias="SUBSTRATE_FALKOR_SOCKET_TIMEOUT_SEC"
    )
    falkor_connect_timeout_sec: float = Field(
        5.0, gt=0, alias="SUBSTRATE_FALKOR_CONNECT_TIMEOUT_SEC"
    )
    # since_last: decay stored activation only by the time since its last decay
    # (metadata activation_decayed_at). legacy: pre-2026-10-06 compounding decay
    # by full age every tick -- rollback only. Validated in
    # orion.substrate.activation.normalize_decay_mode (unknown value raises).
    dynamics_decay_mode: str = Field("since_last", alias="SUBSTRATE_DYNAMICS_DECAY_MODE")
    # source (2026-11-03): activation propagated from a decaying neighbour is
    # decayed once, by that neighbour's clock, not again by the receiver's age.
    # receiver_age: the pre-2026-11-03 double decay -- rollback only. Ignored
    # when SUBSTRATE_DYNAMICS_DECAY_MODE=legacy. Validated in
    # orion.substrate.activation.normalize_propagation_decay_mode.
    dynamics_propagation_decay_mode: str = Field("source", alias="SUBSTRATE_DYNAMICS_PROPAGATION_DECAY_MODE")
    enable_episodic_tick: bool = Field(False, alias="SUBSTRATE_EPISODIC_TICK_ENABLED")
    episodic_tick_interval_sec: float = Field(300.0, alias="SUBSTRATE_EPISODIC_TICK_INTERVAL_SEC")
    # The channel carrying the detector's real output, read by the perception
    # prediction-error listener (P2). (The vision-channel availability tick that
    # also read it was retired 2026-10-02: capability:vision is now fed by the
    # frame router's own report, ENABLE_VISION_ORGAN_REDUCER below.) Chosen over
    # orion:vision:events (~11/hour -- far too sparse to read as liveness) and
    # over orion:vision:frames (0.1s, but pre-detector, so it stays healthy
    # while the eye is blind). Measured live 2026-08-13: one message every 5.0s.
    vision_artifacts_channel: str = Field(
        "orion:vision:artifacts", alias="SUBSTRATE_VISION_ARTIFACTS_CHANNEL"
    )
    # RPC delivery bridge (orion/substrate/rpc_delivery.py): folds every
    # service's RpcHealthSnapshotV1 (orion:rpc_health:snapshot) into one
    # worst-hop timeout ratio on node:substrate.rpc_delivery, which the topology
    # carries to capability:transport reliability_pressure. Off by default in
    # code; the field only sees it once orion-field-digester's
    # ENABLE_RPC_DELIVERY_FIELD_DIGESTION is also on.
    enable_rpc_delivery_bridge: bool = Field(
        False, alias="SUBSTRATE_RPC_DELIVERY_BRIDGE_ENABLED"
    )
    rpc_delivery_tick_interval_sec: float = Field(
        30.0, alias="SUBSTRATE_RPC_DELIVERY_TICK_INTERVAL_SEC"
    )
    rpc_delivery_window_sec: float = Field(600.0, alias="SUBSTRATE_RPC_DELIVERY_WINDOW_SEC")
    # timeouts / max(calls, this): one timeout alone reads at most 1/this.
    rpc_delivery_min_denominator: int = Field(
        10, alias="SUBSTRATE_RPC_DELIVERY_MIN_DENOMINATOR"
    )
    # Health labels / whole hop keys never counted. Defaults: metacog's own
    # dispatch (self-loop), GPU queue wait (capacity, not delivery), and
    # cortex-exec's fail-open 3 s current-turn probe (deadline below normal
    # LLM latency by design).
    rpc_delivery_exclude_labels_raw: str = Field(
        "log_orion_metacognition,gpu_pool_wait,current_turn_probe",
        alias="SUBSTRATE_RPC_DELIVERY_EXCLUDE_LABELS",
    )
    # Cabinet warming -> the workspace competition (attend-to-act loop; orion/autonomy/cabinet_heat.py).
    # Writes node:substrate.cabinet's prediction_error = the cabinet warming error (non-zero only while
    # the cabinet is ELEVATED and RISING >= the threshold within 15 min), so the EXISTING dynamics
    # engine (prediction_error -> dynamic_pressure) admits it to the broadcast like every other
    # prediction-error node. Needs SUBSTRATE_WRITE_PREDICTION_ERROR_NODES and the dynamics tick.
    # OFF in code and in .env_example: it changes what wins Orion's attention -- Juniper flips it.
    enable_cabinet_heat_attention: bool = Field(
        False, alias="SUBSTRATE_CABINET_HEAT_ATTENTION_ENABLED"
    )
    cabinet_heat_tick_interval_sec: float = Field(
        30.0, alias="SUBSTRATE_CABINET_HEAT_TICK_INTERVAL_SEC"
    )
    cabinet_heat_rise_threshold_c: float = Field(
        0.5, ge=0.0, alias="SUBSTRATE_CABINET_HEAT_RISE_THRESHOLD_C"
    )
    # Street events -> the workspace competition (spec 2026-10-20 street
    # continuity, section 6; gate in orion/substrate/street_attention.py).
    # Subscribes to orion:vision:street:events, gates each StreetEventV1 (ring
    # always; others p < 0.05, camera up, under the hourly cap) and writes
    # node:substrate.street's prediction_error every tick: the held salience
    # of a passed event, else 0.0. Also records the street_handoff Rung 6
    # reading. Needs SUBSTRATE_WRITE_PREDICTION_ERROR_NODES. false = kill
    # switch (no listener, no node writes).
    street_attention_enabled: bool = Field(True, alias="SUBSTRATE_STREET_ATTENTION_ENABLED")
    # Forecast surprise -> node:prediction.room (office.temp_c) and node:prediction.body
    # (athena.cabinet_temp_c): mean excess surprise over the last 30 min of independent forecast
    # outcomes (orion/substrate/prediction_surprise.py). Subscribes to orion:prediction:surprise.
    # Needs SUBSTRATE_WRITE_PREDICTION_ERROR_NODES. false = kill switch (no listener, no writes;
    # the nodes age to stale). Producer side: PREDICTION_SURPRISE_EVENTS_ENABLED.
    prediction_surprise_nodes_enabled: bool = Field(
        True, alias="SUBSTRATE_PREDICTION_SURPRISE_NODES_ENABLED"
    )
    prediction_surprise_channel: str = Field(
        "orion:prediction:surprise", alias="SUBSTRATE_PREDICTION_SURPRISE_CHANNEL"
    )
    # Chat-turn surprise -> node:prediction.chat_turn (successor of node:substrate.chat): how much
    # the last 30 min of settled chat turns surprised stance's own bets
    # (orion/substrate/prediction_turn_surprise.py). Subscribes to orion:prediction:turn_surprise.
    # Needs SUBSTRATE_WRITE_PREDICTION_ERROR_NODES. false = kill switch (no listener, no writes; the
    # node ages to stale). Producer side: PREDICTION_TURN_SURPRISE_EVENTS_ENABLED.
    prediction_turn_surprise_node_enabled: bool = Field(
        True, alias="SUBSTRATE_PREDICTION_TURN_SURPRISE_NODE_ENABLED"
    )
    prediction_turn_surprise_channel: str = Field(
        "orion:prediction:turn_surprise", alias="SUBSTRATE_PREDICTION_TURN_SURPRISE_CHANNEL"
    )
    # Family A joint surprise -> node:prediction.body_joint / node:prediction.room_joint (successor of
    # node:substrate.biometrics, #3575): the last 30 min of scored family A joint-group outcomes
    # (orion/substrate/prediction_joint_surprise.py). Subscribes to orion:prediction:joint_surprise.
    # Needs SUBSTRATE_WRITE_PREDICTION_ERROR_NODES. false = kill switch (no listener, no writes; both
    # nodes age to stale). Producer side: PREDICTION_JOINT_SURPRISE_EVENTS_ENABLED.
    prediction_joint_surprise_nodes_enabled: bool = Field(
        True, alias="SUBSTRATE_PREDICTION_JOINT_SURPRISE_NODES_ENABLED"
    )
    prediction_joint_surprise_channel: str = Field(
        "orion:prediction:joint_surprise", alias="SUBSTRATE_PREDICTION_JOINT_SURPRISE_CHANNEL"
    )
    # Street rhythm surprise -> node:prediction.street_rhythm (PE retire design rev 4, item 5): how
    # surprised the walkway rhythm forecast was by who did or didn't appear, over the last 30 min of
    # scored outcomes (orion/substrate/prediction_street_rhythm.py). Subscribes to
    # orion:prediction:street_rhythm_surprise; writes on outcomes only. World node, SHADOW until its
    # 7-day calm check passes (orion/schemas/attention_candidate.py STREET_RHYTHM_SHADOW): written and
    # recorded, fenced from attention and curiosity. false = kill switch (no listener, no writes).
    # Producer side: PREDICTION_STREET_RHYTHM_EVENTS_ENABLED.
    prediction_street_rhythm_node_enabled: bool = Field(
        True, alias="SUBSTRATE_PREDICTION_STREET_RHYTHM_NODE_ENABLED"
    )
    prediction_street_rhythm_channel: str = Field(
        "orion:prediction:street_rhythm_surprise", alias="SUBSTRATE_PREDICTION_STREET_RHYTHM_CHANNEL"
    )
    street_events_channel: str = Field(
        "orion:vision:street:events", alias="SUBSTRATE_STREET_EVENTS_CHANNEL"
    )
    # Gate passes allowed in any trailing hour (rings count toward it but are
    # never refused). The cap on how often the street can take the top slot.
    street_attention_max_per_hour: int = Field(
        4, ge=0, alias="SUBSTRATE_STREET_ATTENTION_MAX_PER_HOUR"
    )
    # How long one passed event holds the node up. >= 2 broadcast intervals
    # (30 s) so at least two attention cycles see it; at the cap that is 4 x
    # 90 s = 10% of an hour, the top-decile edge, so a street at its cap all
    # week habituates out of the "high" band on its own.
    street_attention_hold_sec: float = Field(
        90.0, gt=0.0, alias="SUBSTRATE_STREET_ATTENTION_HOLD_SEC"
    )
    street_attention_tick_interval_sec: float = Field(
        30.0, gt=0.0, alias="SUBSTRATE_STREET_ATTENTION_TICK_INTERVAL_SEC"
    )
    # A camera is "up" when the runtime saw a frame from it on
    # orion:vision:artifacts within this many seconds (the perception
    # listener records it; with that listener off every non-ring event reads
    # camera_unseen and is refused).
    street_camera_up_max_age_sec: float = Field(
        600.0, gt=0.0, alias="SUBSTRATE_STREET_CAMERA_UP_MAX_AGE_SEC"
    )
    # Room arrival events -> node:substrate.room_arrival (issue #4537).
    room_attention_enabled: bool = Field(True, alias="SUBSTRATE_ROOM_ATTENTION_ENABLED")
    room_events_channel: str = Field(
        "orion:vision:room:events", alias="SUBSTRATE_ROOM_EVENTS_CHANNEL"
    )
    room_attention_tick_interval_sec: float = Field(
        30.0, gt=0.0, alias="SUBSTRATE_ROOM_ATTENTION_TICK_INTERVAL_SEC"
    )
    room_camera_up_max_age_sec: float = Field(
        180.0, gt=0.0, alias="SUBSTRATE_ROOM_CAMERA_UP_MAX_AGE_SEC"
    )
    room_attention_stream_ids: str = Field("cam0", alias="SUBSTRATE_ROOM_ATTENTION_STREAMS")
    room_arrival_look_enabled: bool = Field(True, alias="SUBSTRATE_ROOM_ARRIVAL_LOOK_ENABLED")
    room_look_request_channel: str = Field(
        "orion:vision:room:look:request", alias="SUBSTRATE_ROOM_LOOK_REQUEST_CHANNEL"
    )
    attention_world_hub_enabled: bool = Field(True, alias="SUBSTRATE_ATTENTION_WORLD_HUB_ENABLED")
    # Strain news -> the workspace competition (docs/superpowers/specs/2026-10-20-strain-loop-design.md
    # Part 2; orion/regulation/strain_news.py). Reads orion:regulation:latest every tick and writes
    # node:substrate.strain's prediction_error = 1.0 on a strain news event (onset / escalation /
    # reminder; <= 8 per local day, >= 30 min apart), held for attention's 300 s orienting window,
    # else a calm 0.0. An unknown or stale regulation reading writes nothing. ON (ship flags on).
    enable_strain_attention: bool = Field(True, alias="SUBSTRATE_STRAIN_ATTENTION_ENABLED")
    # Feeling Patch 2: read Redis orion:feeling:news and write node:substrate.feeling. Ship on.
    feeling_attention_enabled: bool = Field(True, alias="FEELING_ATTENTION_ENABLED")
    feeling_attention_tick_interval_sec: float = Field(
        30.0, ge=5.0, alias="FEELING_ATTENTION_TICK_INTERVAL_SEC"
    )
    # A feeling that wins a stored contest keeps its transition id in the row and goes to Redis orion:feeling:won
    # (design 2026-12-30-noticing-a-feeling). One switch, also in orion-durable-runs and orion-harness-governor.
    feeling_noticed_enabled: bool = Field(True, alias="FEELING_NOTICED_ENABLED")
    strain_attention_tick_interval_sec: float = Field(
        30.0, ge=5.0, alias="SUBSTRATE_STRAIN_ATTENTION_TICK_INTERVAL_SEC"
    )
    # Orion's local day for the strain news daily cap. Same key and default as orion-durable-runs.
    orion_situation_timezone: str = Field("America/Denver", alias="ORION_SITUATION_TIMEZONE")
    rpc_health_snapshot_channel: str = Field(
        "orion:rpc_health:snapshot", alias="SUBSTRATE_RPC_HEALTH_SNAPSHOT_CHANNEL"
    )
    # Window + tick interval must stay under receipt retention (default 30 min),
    # or completed windows will already be pruned when consolidated.
    episodic_window_seconds: int = Field(900, alias="SUBSTRATE_EPISODIC_WINDOW_SECONDS")
    episodic_max_receipts: int = Field(64, alias="SUBSTRATE_EPISODIC_MAX_RECEIPTS")
    episodic_retention_days: float = Field(14.0, alias="SUBSTRATE_EPISODIC_RETENTION_DAYS")
    enable_attention_broadcast: bool = Field(False, alias="ORION_ATTENTION_BROADCAST_ENABLED")
    attention_broadcast_interval_sec: float = Field(
        30.0, alias="ORION_ATTENTION_BROADCAST_INTERVAL_SEC"
    )
    # Same limit for the attention contest. The longest normal gap between rows
    # was 436 s over the week to 2026-12-15.
    attention_broadcast_tick_timeout_sec: float = Field(
        900.0, gt=0, alias="ORION_ATTENTION_BROADCAST_TICK_TIMEOUT_SEC"
    )
    attention_broadcast_min_salience: float = Field(
        0.05, alias="ORION_ATTENTION_BROADCAST_MIN_SALIENCE"
    )
    # Append-only companion log to the singleton substrate_attention_broadcast_
    # projection table (see manual_migration_attention_broadcast_log_v1.sql).
    # 168h (7 days) covers the Phase 1/2/3 replay scripts' default 48h analysis
    # window with margin.
    attention_broadcast_log_retention_hours: float = Field(
        168.0, alias="ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS"
    )
    # Car session hold on the attention broadcast. On: the written row carries
    # held_open_loop_id, held_node_ids, and held_since, including null when the
    # hold is clear. Off: those keys are omitted. Ships on (Juniper 2026-12-12)
    # so a later pull request is not required to enable it. Rebuild Hub from
    # this commit with substrate-runtime. The message Hub sends to thought
    # drops the three keys, so an older thought does not fail the turn.
    # The stamp ceiling lives on sql-writer (ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC).
    attention_world_body_enabled: bool = Field(True, alias="ATTENTION_WORLD_BODY_ENABLED")
    # Prediction-error magnitude history (docs/superpowers/specs/2026-10-02-
    # reverie-prediction-error-magnitude-proposal.md, step 1). When on, the
    # attention-broadcast tick records each node:substrate.* node's
    # prediction_error into substrate_node_prediction_error_history (only
    # when its observed_at moved) and attaches OpenLoopV1.magnitude to
    # broadcast loops. Default off: OpenLoopV1 is extra="forbid", so every
    # broadcast consumer must be rebuilt BEFORE this is turned on. Apply
    # manual_migration_node_prediction_error_history_v1.sql first.
    pe_history_enabled: bool = Field(True, alias="SUBSTRATE_PE_HISTORY_ENABLED")
    # Floor 25h: below that the prune would delete the readings the 24h and
    # prior-24h windows need (0 would delete every row just written). Below
    # 168 the 7-day fields silently cover less than 7 days after a restart.
    pe_history_retention_hours: float = Field(
        168.0, ge=25.0, alias="SUBSTRATE_PE_HISTORY_RETENTION_HOURS"
    )
    # Signal history (substrate_node_signal_history) has no flag since PE retire Patch 3
    # (2026-11-24): all five signal nodes (cabinet/strain/street alarms, room/walkway camera scene
    # change) live ONLY in that table, so it is always written and pruned at this retention.
    # SUBSTRATE_SIGNAL_HISTORY_ENABLED (Patch 1's dual-write flag) is gone.
    # Minimum |median_1h - median_prior_24h| before trend reads rising/settling
    # (the effective threshold is max(this, 0.5 * (p90_7d - p50_7d))). A knob,
    # not a finding.
    pe_trend_min_delta: float = Field(0.01, alias="ORION_REVERIE_PE_TREND_MIN_DELTA")
    # World-first attention (docs/superpowers/specs/2026-10-07-orion-self-
    # calibration-design.md, section A; Juniper 2026-10-10). On: the broadcast
    # competition attends to the world (chat activity, camera surprise) when it
    # is busier than its own usual, and to a body node only when its prediction
    # error is high/unusual against its own 7 days; a calm tick has no winner.
    # Needs SUBSTRATE_PE_HISTORY_ENABLED (without magnitudes every body node is
    # absent). false = the previous dynamic-pressure Borda competition exactly.
    attention_world_first_enabled: bool = Field(True, alias="ATTENTION_WORLD_FIRST_ENABLED")
    # Accepted world-pulse reading links are one bounded external candidate in
    # the world-first contest. Chat always yields reading on the same tick.
    attention_world_reading_enabled: bool = Field(True, alias="ATTENTION_WORLD_READING_ENABLED")
    # world:play (game company patch 4, orion.attention.world_first.play_candidate): someone plays on the Retro
    # service. Competes only while Orion watches the open sitting; chat always wins over it.
    attention_world_play_enabled: bool = Field(True, alias="ATTENTION_WORLD_PLAY_ENABLED")
    # world:play hunger (2026-11-25): while Orion watches, play competes on how long attention has gone
    # without it in this sitting (orion.attention.world_first.play_hunger, tau PLAY_HUNGER_TAU_SEC), not on the
    # top tenth of its own week; a win resets it. false = the band rule exactly. Ships on (Juniper's rule).
    attention_world_play_hunger_enabled: bool = Field(True, alias="ATTENTION_WORLD_PLAY_HUNGER_ENABLED")
    # Mind design step 5 (orion/attention/reactions.py): what an organ or replicant made of a thought that won attention
    # competes as one candidate, thought:reaction, and names the thought it answers. OFF until Juniper says yes, and
    # never on during an attention winner test: it adds a source to the contest. Needs the 2026-12-24 read grant. false = not read.
    attention_reactions_enabled: bool = Field(False, alias="ATTENTION_REACTIONS_ENABLED")
    # Mind design step 6 (orion/feeling/shift.py): while Orion has been strained or engaged for longer than is usual for
    # them, a source that is only "high" for itself does not get in. OFF for the same reason. false = not read.
    arousal_spell_attention_enabled: bool = Field(False, alias="AROUSAL_SPELL_ATTENTION_ENABLED")
    # Event-written body nodes (glossary semantics: one reading per event,
    # carried forward) compete only for 300 s after the event that wrote
    # them, fading in rank (orion.attention.world_first.
    # EVENT_ORIENTING_WINDOW_SEC). World-first only. false = world-first
    # without the fade. Ships on (Juniper's rule).
    attention_event_decay_enabled: bool = Field(True, alias="ATTENTION_EVENT_DECAY_ENABLED")
    # Continuous body signals must last (spec docs/superpowers/specs/2026-10-16-
    # attention-continuous-signal-quota-design.md, option (b)). A body node the
    # glossary marks as read every tick (biometrics, bus_synaptic) qualifies
    # only when hot for more than 300 s of the last 600 s of its own readings
    # and hot now (orion.attention.sustained). false = today's verdict exactly.
    # Ships on (Juniper's rule).
    attention_sustained_body_enabled: bool = Field(True, alias="ATTENTION_SUSTAINED_BODY_ENABLED")

    # System One / Kev appraisal. Rides the attention-broadcast cadence,
    # persists a compiled frame, emits a grammar shadow, and publishes the
    # typed frame on orion:system_one:appraisal. Per-question consumers are
    # promoted independently: curiosity_pull is an endogenous-curiosity
    # admission gate; reverie_fit / attention_interrupt / deliberation_need
    # remain observational until separately justified.
    enable_system_one_appraisal: bool = Field(
        True, alias="SUBSTRATE_SYSTEM_ONE_APPRAISAL_ENABLED"
    )
    system_one_base_url: str = Field("", alias="SUBSTRATE_SYSTEM_ONE_BASE_URL")
    system_one_model: str = Field("kev-latest", alias="SUBSTRATE_SYSTEM_ONE_MODEL")
    system_one_provider: str = Field("kev", alias="SUBSTRATE_SYSTEM_ONE_PROVIDER")
    system_one_api_key: str = Field("", alias="SUBSTRATE_SYSTEM_ONE_API_KEY")
    system_one_timeout_sec: float = Field(
        3.0, gt=0.0, alias="SUBSTRATE_SYSTEM_ONE_TIMEOUT_SEC"
    )
    system_one_ttl_sec: float = Field(
        90.0, gt=0.0, alias="SUBSTRATE_SYSTEM_ONE_TTL_SEC"
    )
    system_one_retention_hours: float = Field(
        168.0, gt=0.0, alias="SUBSTRATE_SYSTEM_ONE_RETENTION_HOURS"
    )
    system_one_field_frame_max_age_sec: float = Field(
        10.0, ge=0.0, alias="SUBSTRATE_SYSTEM_ONE_FIELD_FRAME_MAX_AGE_SEC"
    )
    system_one_max_open_loops: int = Field(
        6, ge=1, le=32, alias="SUBSTRATE_SYSTEM_ONE_MAX_OPEN_LOOPS"
    )
    system_one_max_targets: int = Field(
        5, ge=1, le=32, alias="SUBSTRATE_SYSTEM_ONE_MAX_TARGETS"
    )
    # When true, endogenous curiosity skips the System One admission gate and
    # uses legacy evaluator-on-seeds behavior. Default false = gate is live.
    system_one_curiosity_gate_kill_switch: bool = Field(
        False, alias="SUBSTRATE_SYSTEM_ONE_CURIOSITY_GATE_KILL_SWITCH"
    )
    # Max age of a System One frame for the curiosity consumer. Frames older
    # than this fail open to legacy evaluator behavior even if expires_at
    # has not yet elapsed.
    system_one_curiosity_max_age_sec: float = Field(
        120.0, gt=0.0, alias="SUBSTRATE_SYSTEM_ONE_CURIOSITY_MAX_AGE_SEC"
    )
    # AST/HOT self-model live tick (docs/superpowers/specs/2026-07-29-ast-hot-
    # reducer-live-ticking-design.md). Appended to the tail of
    # _attention_broadcast_tick() -- no separate timer, rides that tick's own
    # ORION_ATTENTION_BROADCAST_INTERVAL_SEC cadence (broadcast is the
    # slowest of the two real inputs, so there's no resolution to gain from a
    # faster independent timer). Default-off, matching every other tick in
    # this file (dynamics, bus_synaptic, episodic) -- flip only after a live-
    # data sanity check against the new substrate_attention_self_model table.
    enable_attention_self_model_tick: bool = Field(
        False, alias="SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED"
    )
    # In-process rolling-window size for prediction_error_trend_by_domain
    # (orion/substrate/prediction_error_trend.py), appended once per
    # attention-broadcast tick (~30s cadence by default) rather than once per
    # ~2s field-lane tick like the offline replay script's own
    # PREDICTION_ERROR_TREND_WINDOW_TICKS=30 default.
    #
    # 2026-08-19: calibrated via real TRAIN/TEST validation, closing the gap
    # this constant's own comment previously flagged ("not independently
    # calibrated"). Swept {2, 10 (the old default), 30} against real
    # substrate_attention_self_model biometrics prediction_error history
    # (19,425 ticks, 7-day span, this exact ~30s cadence -- see
    # docs/superpowers/pr-reports/2026-08-19-l6-item34-hit-it-all-pr.md for the
    # full methodology, chronological 70/30 split, held-out TEST results):
    #   window= 2: TEST reversion accuracy 61.9% (n=4885, z=+16.6 vs 50% null)
    #   window=10: TEST reversion accuracy 56.4% (n=5300, z=+9.3)  <- old default
    #   window=30: TEST reversion accuracy 54.2% (n=5293, z=+6.1) <- offline default
    # window=2 wins on held-out TEST, not just TRAIN it was tuned on (TEST
    # accuracy is actually slightly *higher* than TRAIN's 59.9% -- not an
    # overfit result). This is item 4 sub-idea #3's original "hit it all"
    # deliverable, paused since 2026-07-23 by a Postgres data loss that also
    # wiped the table this validation used to depend on (substrate_field_state,
    # since repurposed for unrelated content -- see
    # project_item4_predicted_shift_reversion_paused_data_loss.md's 2026-08-19
    # correction). Real trade-off, not a free win: at window=2, mid=1, so the
    # trend is a single-prior-sample vs single-recent-sample comparison -- very
    # reactive, no smoothing. Validated on biometrics only (the only domain
    # with enough real variance, same caveat as the reversion-sign fix itself
    # -- docs/superpowers/specs/2026-07-23-predicted-shift-reversion-finding.md),
    # applied uniformly for the same reasoned-extrapolation reason that doc
    # already accepted for the sign fix.
    attention_self_model_trend_window_ticks: int = Field(
        2, alias="SUBSTRATE_ATTENTION_SELF_MODEL_TREND_WINDOW_TICKS"
    )
    # Omit a domain's prediction_error from the self-model's
    # prediction_error_confidence (and trend buffer) when its Falkor node's
    # temporal.observed_at is older than the shared 1800 s horizon
    # (orion/substrate/prediction_error_freshness.py). Omit, not fade: a faded
    # value reads as calm. false restores the old read-every-node behavior.
    attention_self_model_omit_stale_pe: bool = Field(
        True, alias="SUBSTRATE_ATTENTION_SELF_MODEL_OMIT_STALE_PE"
    )
    # Same 168h (7-day) default as attention_broadcast_log_retention_hours
    # above -- covers this repo's default 48h analysis-window scripts with
    # margin.
    attention_self_model_log_retention_hours: float = Field(
        168.0, alias="SUBSTRATE_ATTENTION_SELF_MODEL_LOG_RETENTION_HOURS"
    )
    # orion-heartbeat's /h1 ensemble verdict, fetched once per
    # _attention_self_model_tick() (~30s cadence, same tick this rides) and
    # threaded into reduce_attention_self_model()'s heartbeat_h1 param.
    # Empty string (default) disables the fetch entirely -- this reducer
    # already treats a missing heartbeat_h1 input as honestly absent, so
    # there's no separate enable flag needed beyond the URL itself being
    # set. Named SUBSTRATE_HEARTBEAT_H1_* (not HEARTBEAT_*) to avoid
    # colliding with this file's own unrelated `heartbeat_interval_sec`
    # above, which is this service's own bus-native SystemHealthV1
    # heartbeat cadence -- a different concept entirely.
    heartbeat_h1_url: str = Field("", alias="SUBSTRATE_HEARTBEAT_H1_URL")
    heartbeat_h1_fetch_timeout_sec: float = Field(
        2.0, alias="SUBSTRATE_HEARTBEAT_H1_FETCH_TIMEOUT_SEC"
    )
    enable_endogenous_curiosity: bool = Field(
        False, alias="ORION_ENDOGENOUS_CURIOSITY_ENABLED"
    )
    endogenous_curiosity_kill_switch: bool = Field(
        False, alias="ORION_ENDOGENOUS_CURIOSITY_KILL_SWITCH"
    )
    endogenous_curiosity_budget: int = Field(3, alias="ORION_ENDOGENOUS_CURIOSITY_BUDGET")
    endogenous_curiosity_min_repair_level: float = Field(
        0.6, alias="ORION_ENDOGENOUS_CURIOSITY_MIN_REPAIR_LEVEL"
    )
    endogenous_curiosity_tick_interval_sec: float = Field(
        60.0, alias="ORION_ENDOGENOUS_CURIOSITY_TICK_INTERVAL_SEC"
    )
    # Candidate-set retention. Felt-state / Hub readers only need the newest
    # fresh row, but gate_json calibration lineage needs multi-week history.
    # Live footprint ~3MB/day → ~90MB at 30d — acceptable on Athena SQL.
    endogenous_curiosity_candidate_retention_hours: float = Field(
        720.0, gt=0.0, alias="ORION_ENDOGENOUS_CURIOSITY_CANDIDATE_RETENTION_HOURS"
    )
    # After the curiosity decision, attach each stored seed's accepted-claim
    # links (focal_edge_refs / boundary_edge_refs / neighbor_node_refs /
    # projection_endpoint_node_refs) plus a gate_json.neighborhood receipt.
    # Never changes ranking. False = rows exactly as before 2026-10-10.
    endogenous_curiosity_seed_neighborhood_enabled: bool = Field(
        True, alias="ORION_ENDOGENOUS_CURIOSITY_SEED_NEIGHBORHOOD_ENABLED"
    )
    # An accepted reading link (journal, world_pulse_read_stage2) mints one
    # unscored curiosity seed on its two endpoints, once per assertion revision.
    endogenous_curiosity_link_seeds_enabled: bool = Field(
        True, alias="ORION_ENDOGENOUS_CURIOSITY_LINK_SEEDS_ENABLED"
    )
    # Per-tick cap, clamped to HARD_LINK_SEED_CEILING (4) in code.
    endogenous_curiosity_link_seed_cap: int = Field(
        2, ge=0, alias="ORION_ENDOGENOUS_CURIOSITY_LINK_SEED_CAP"
    )
    # Only links applied within this window are seeded. Clamped to the
    # candidate retention so the idempotency check can still see old seeds.
    endogenous_curiosity_link_seed_lookback_hours: float = Field(
        168.0, gt=0.0, alias="ORION_ENDOGENOUS_CURIOSITY_LINK_SEED_LOOKBACK_HOURS"
    )
    # Self-tab brain-EKG frame producer. Enabled by default (operator directive).
    brain_frame_enabled: bool = Field(True, alias="SUBSTRATE_BRAIN_FRAME_ENABLED")
    brain_frame_interval_sec: float = Field(5.0, alias="BRAIN_FRAME_INTERVAL_SEC")
    brain_frame_retention_hours: int = Field(24, alias="BRAIN_FRAME_RETENTION_HOURS")
    brain_frame_sample_nodes: int = Field(40, alias="BRAIN_FRAME_SAMPLE_NODES")
    brain_frame_sample_edges: int = Field(60, alias="BRAIN_FRAME_SAMPLE_EDGES")
    brain_frame_firing_threshold: float = Field(0.5, alias="BRAIN_FRAME_FIRING_THRESHOLD")
    brain_frame_starving_threshold: float = Field(0.1, alias="BRAIN_FRAME_STARVING_THRESHOLD")
    # A dimension renders stale when generated_at - as_of exceeds its cadence.
    # (BRAIN_FRAME_SELF_STATE_CADENCE_SEC retired 2026-10-07 with the
    # self_state brain region -- its source table had 0 rows.)
    brain_frame_spotlight_cadence_sec: float = Field(
        30.0, alias="BRAIN_FRAME_SPOTLIGHT_CADENCE_SEC"
    )
    biometrics_grammar_batch_limit: int = Field(50, alias="BIOMETRICS_GRAMMAR_BATCH_LIMIT")
    execution_grammar_batch_limit: int = Field(100, alias="EXECUTION_GRAMMAR_BATCH_LIMIT")
    transport_grammar_batch_limit: int = Field(500, alias="TRANSPORT_GRAMMAR_BATCH_LIMIT")
    reducer_heartbeat_stale_sec: float = Field(120.0, alias="REDUCER_HEARTBEAT_STALE_SEC")
    reducer_poison_max_retries: int = Field(3, alias="REDUCER_POISON_MAX_RETRIES")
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
    enable_post_turn_closure_listener: bool = Field(
        True,
        alias="ENABLE_POST_TURN_CLOSURE_LISTENER",
    )
    # Juniper's answers to Orion's asks (walkway camera idea 3). A named
    # vision_individual becomes an EntityNodeV1 (app/ask_answered_listener.py).
    channel_ask_answered: str = Field(
        "orion:ask:answered",
        alias="CHANNEL_ASK_ANSWERED",
    )
    enable_ask_answered_listener: bool = Field(
        True,
        alias="ENABLE_ASK_ANSWERED_LISTENER",
    )
    # Walkway rollups -> "seen on <day>" links for named people (app/walkway_seen_loop.py):
    # reads complete vision_rollup day rows, links existing entity:vision_individual:* nodes
    # to one day evidence node. false = no links written.
    walkway_seen_enabled: bool = Field(True, alias="WALKWAY_SEEN_ENABLED")
    walkway_seen_interval_sec: float = Field(1800.0, gt=0.0, alias="WALKWAY_SEEN_INTERVAL_SEC")
    walkway_seen_streams: str = Field("walkway", alias="WALKWAY_SEEN_STREAMS")
    walkway_seen_lookback_days: int = Field(3, ge=1, alias="WALKWAY_SEEN_LOOKBACK_DAYS")
    # person / person_link rows (PR #2852) -> one graph node per person and an instance_of
    # claim per named camera cluster, via the journal (app/person_graph_loop.py). false = none written.
    person_graph_enabled: bool = Field(True, alias="PERSON_GRAPH_ENABLED")
    person_graph_interval_sec: float = Field(600.0, gt=0.0, alias="PERSON_GRAPH_INTERVAL_SEC")
    # Same pass: move each named camera cluster node's observed_at to its newest sighting
    # (vision_individual.last_seen_at) and give it a 6 h half-life, so "seen recently" rises
    # and fades. false = no sighting writes (nodes fade to rest within a day).
    person_sighting_refresh_enabled: bool = Field(True, alias="PERSON_SIGHTING_REFRESH_ENABLED")
    # Voluntary attention (ORION_ATTENTION_TOPDOWN_ENABLED) goal-context feed:
    # populates the in-memory active-goal store from GoalProposalV1 events.
    channel_goal_proposal: str = Field(
        "orion:memory:goals:proposed",
        alias="CHANNEL_GOAL_PROPOSAL",
    )
    grammar_event_channel: str = Field("orion:grammar:event", alias="GRAMMAR_EVENT_CHANNEL")
    accepted_pressure_grammar_channel: str = Field(
        "orion:grammar:accepted-pressure",
        alias="ACCEPTED_PRESSURE_GRAMMAR_CHANNEL",
    )
    publish_accepted_pressure_grammar: bool = Field(
        True,
        alias="PUBLISH_ACCEPTED_PRESSURE_GRAMMAR",
    )
    substrate_cursor_tail_seed_on_lag: bool = Field(
        False,
        alias="SUBSTRATE_CURSOR_TAIL_SEED_ON_LAG",
    )
    substrate_cursor_lag_resync_hours: float = Field(6.0, alias="SUBSTRATE_CURSOR_LAG_RESYNC_HOURS")
    substrate_cursor_reset_operator_token: str = Field(
        "",
        alias="SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN",
    )
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    receipt_retention_success_minutes: int = Field(
        30, alias="ORION_RECEIPT_RETENTION_SUCCESS_MINUTES"
    )
    receipt_retention_error_hours: int = Field(6, alias="ORION_RECEIPT_RETENTION_ERROR_HOURS")
    receipt_full_payload_success: bool = Field(False, alias="ORION_RECEIPT_FULL_PAYLOAD_SUCCESS")
    receipt_full_payload_sample_rate: float = Field(
        0.0, alias="ORION_RECEIPT_FULL_PAYLOAD_SAMPLE_RATE"
    )
    receipt_max_table_gb: float = Field(25.0, alias="ORION_RECEIPT_MAX_TABLE_GB")
    receipt_warn_table_gb: float = Field(15.0, alias="ORION_RECEIPT_WARN_TABLE_GB")
    receipt_critical_table_gb: float = Field(20.0, alias="ORION_RECEIPT_CRITICAL_TABLE_GB")
    receipt_emergency_metadata_only: bool = Field(
        True, alias="ORION_RECEIPT_EMERGENCY_METADATA_ONLY"
    )
    receipt_prune_interval_sec: float = Field(300.0, alias="ORION_RECEIPT_PRUNE_INTERVAL_SEC")
    receipt_prune_batch_size: int = Field(10000, alias="ORION_RECEIPT_PRUNE_BATCH_SIZE")
    receipt_postgres_data_path: str = Field(
        "/mnt/postgres", alias="ORION_RECEIPT_POSTGRES_DATA_PATH"
    )
    receipt_disk_critical_pct: float = Field(85.0, alias="ORION_RECEIPT_DISK_CRITICAL_PCT")

    # Orion embodiment (mind-to-sprite) hooks — all default off / empty-safe.
    embodiment_c_tick_enabled: bool = Field(False, alias="EMBODIMENT_C_TICK_ENABLED")
    embodiment_perception_substrate_enabled: bool = Field(
        False, alias="EMBODIMENT_PERCEPTION_SUBSTRATE_ENABLED"
    )
    embodiment_channel_intent: str = Field(
        "orion:embodiment:intent", alias="EMBODIMENT_CHANNEL_INTENT"
    )
    embodiment_channel_perception: str = Field(
        "orion:embodiment:perception", alias="EMBODIMENT_CHANNEL_PERCEPTION"
    )
    # Still real: cached by the embodiment C producer (embodiment_c_tick_enabled)
    # below via _drive_state_listener_loop. The optional legacy substrate-graph
    # materialization that used to also listen on this + a drives_audit_channel
    # (DRIVE_STATE_SUBSTRATE_MATERIALIZATION_ENABLED) was removed 2026-07-30:
    # DriveStateV1/DriveAuditV1 are write-never now that DriveEngine (the only
    # producer) is deleted, so that path was permanently dead weight, not a live
    # toggle. See services/orion-substrate-runtime/app/worker.py.
    drives_state_channel: str = Field(
        "orion:memory:drives:state", alias="EMBODIMENT_DRIVES_STATE_CHANNEL"
    )
    # Cabinet ambient spike cognition consumer (v2 step 2): subscribe to
    # orion:cabinet:ambient:spike, publish a grammar trace, bump
    # cabinet_ambient_audio_activity on the node for field digester.
    enable_cabinet_ambient_spike_consumer: bool = Field(
        True, alias="SUBSTRATE_CABINET_AMBIENT_SPIKE_CONSUMER_ENABLED"
    )
    cabinet_ambient_spike_channel: str = Field(
        "orion:cabinet:ambient:spike", alias="CABINET_AMBIENT_SPIKE_CHANNEL"
    )
    # Codebase delta listener (orion:substrate:codebase_delta, producer
    # orion-cocreation-signals). Scores each delta and appends it to
    # substrate_codebase_mass_baseline + substrate_codebase_delta_log (Hub
    # co-creation tab, self-study). Renamed 2026-11-13 from
    # SUBSTRATE_WRITE_CODEBASE_PREDICTION_ERROR_NODE: node:substrate.codebase
    # was retired (PE suite rebuild), so this flag no longer writes a node.
    enable_codebase_delta_listener: bool = Field(
        True, alias="SUBSTRATE_CODEBASE_DELTA_LISTENER_ENABLED"
    )
    codebase_delta_channel: str = Field(
        "orion:substrate:codebase_delta", alias="CHANNEL_CODEBASE_DELTA"
    )
    # Append-only substrate_codebase_mass_baseline retention -- this domain's
    # tick cadence is far coarser than the AST self-model's (real events at
    # minutes-to-hours granularity, not a 30s broadcast cadence), so 30 days
    # is a real-world-comparable window, not copied verbatim from
    # ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS's 7-day default.
    codebase_mass_baseline_retention_days: float = Field(
        30.0, alias="SUBSTRATE_CODEBASE_MASS_BASELINE_RETENTION_DAYS"
    )
    # Append-only substrate_codebase_delta_log retention. Longer than the
    # baseline table's 30 days on purpose: this table holds the raw per-tick
    # payload (real commit counts, PR numbers, graph deltas) that a future
    # Hub "cocreation signals" analytics tab needs real history to plot --
    # the baseline table only needs its latest row functionally, this one's
    # whole point is accumulated history.
    codebase_delta_log_retention_days: float = Field(
        180.0, alias="SUBSTRATE_CODEBASE_DELTA_LOG_RETENTION_DAYS"
    )

    # Perceptual prediction error (P2, docs/superpowers/specs/2026-08-12-
    # perception-frontier-design.md): a two-stage 0-1 surprise score per
    # camera stream (updated 2026-08-19, review finding -- this comment
    # used to describe only stage 1 and was stale the moment stage 2
    # shipped the same day). Stage 1: raw magnitude
    # `1 - cos(frame_embedding, EWMA_embedding)`. Stage 2: that magnitude
    # z-scored against a second EWMA baseline of the magnitude itself,
    # saturating at 3-sigma -- see orion/substrate/prediction_error.py::
    # perception_prediction_error()'s own docstring for why stage 1 alone
    # (the value this flag published for its first day live) was found
    # numerically incomparable to every other prediction_error domain's
    # min_error threshold and migrated to include stage 2. Own explicit
    # flag, not piggybacked on SUBSTRATE_VISION_CHANNEL_TICK_ENABLED (retired
    # 2026-10-02, see ENABLE_VISION_ORGAN_REDUCER) or
    # SUBSTRATE_WRITE_PREDICTION_ERROR_NODES -- same domain-independence
    # convention every tick in this file follows (bus_synaptic vs
    # vision_channel vs codebase all have their own flags despite
    # structural similarity). Distinct from node:substrate.vision's P3
    # channels: perception_staleness measures ARRIVAL TIMING,
    # perception_yield measures the detector's OBJECT COUNT; this measures
    # the embedding model's own CONTENT ENCODING of the frame (see
    # orion/substrate/prediction_error.py's P2 section for the full
    # independence check).
    #
    # This Field's own default stays False (an operator with no .env
    # override gets the conservative default); Juniper's explicit
    # go-ahead to flip the live .env to true landed as a separate commit
    # the same day as the original shadow-only PR (chore(substrate-
    # runtime): enable P2 shadow tick by default) -- SUBSTRATE_PERCEPTION_
    # PREDICTION_ERROR_TICK_ENABLED=true is live on this host now, so the
    # live-data sanity check documented in perception_prediction_error()'s
    # own docstring is not a future gate, it already ran once (against
    # stage 1) and needs re-running against stage 2's real output before
    # a min_error crossing here should be trusted for any consumer
    # decision.
    enable_perception_prediction_error_tick: bool = Field(
        False, alias="SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_ENABLED"
    )
    # Clock-driven companion tick to the event-driven listener above -- writes
    # node:substrate.perception (prediction_error + embedding_staleness) on a
    # fixed interval regardless of whether a new embedding arrived this tick.
    # Not optional: an event-only write would reproduce the node:substrate.
    # route decay-to-zero incident CLAUDE.md section 0A names -- silence would
    # mean this node is never rewritten again, and orion-field-digester's
    # generic per-tick staleness decay would multiply whatever was last
    # written toward 0.0 forever, indistinguishable from genuine calm. Same
    # 30s default as bus_synaptic/vision_channel above.
    perception_prediction_error_tick_interval_sec: float = Field(
        30.0, alias="SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_INTERVAL_SEC"
    )
    # Append-only substrate_perception_embedding_baseline retention, same
    # 30-day convention as codebase_mass_baseline_retention_days above (each
    # stream's own running EWMA state only needs its latest row functionally).
    perception_baseline_retention_days: float = Field(
        30.0, alias="SUBSTRATE_PERCEPTION_BASELINE_RETENTION_DAYS"
    )
    # Camera streams (comma-separated stream names) whose surprise feeds
    # node:substrate.perception_walkway instead of node:substrate.perception
    # (2026-10-15). The outdoor walkway camera samples a busy street at 2
    # frames/s; sharing one node let it overwrite the room cameras' reading.
    # Every stream NOT listed keeps feeding node:substrate.perception. Same
    # tick, flag and interval as the room node. To fold every stream back into
    # the room node (pre-2026-10-15 behaviour) set it to a name no camera uses,
    # e.g. "none" -- compose's ${...:-walkway} turns an empty value back into
    # "walkway".
    perception_walkway_stream_ids: str = Field(
        "walkway", alias="SUBSTRATE_PERCEPTION_WALKWAY_STREAM_IDS"
    )
    # Streams scored and logged (substrate_perception_* log line, per-stream
    # baseline row) but feeding no node: neither the room node nor the
    # walkway node (2026-10-17, the Ring doorbell -- event bursts would
    # overwrite the walkway node's score and warm-up count). Checked before
    # the walkway list. compose's ${...:-doorbell,body_car} turns an empty
    # value back into the default; set a name no camera uses (e.g. "none") to
    # disable. body_car (2026-12-25): the roaming car's own view. Its scene
    # changes because Orion drives, so it must not read as a change in the room.
    perception_log_only_stream_ids: str = Field(
        "doorbell,body_car", alias="SUBSTRATE_PERCEPTION_LOG_ONLY_STREAM_IDS"
    )
    # Health monitor -> orion-notify attention alerts. Edge-triggered (fires only
    # on healthy->unhealthy transitions), not polled-and-spammed.
    health_check_interval_sec: float = Field(
        900.0, alias="SUBSTRATE_RUNTIME_HEALTH_CHECK_INTERVAL_SEC"
    )
    # Before paging on a fresh unhealthy transition, wait this long and recheck
    # once -- filters out single-tick reducer-health blips without delaying a
    # genuinely sustained incident by more than this.
    #
    # 2026-07-31: the example that used to be cited here ("one cursor commit
    # racing transient DB pressure, self-healing on the very next poll") was
    # wrong. That alert was a detector bug -- `classify()` treated the normal
    # in-flight ordering between `record_success()` and `record_cursor_advance()`
    # as a commit failure, ~20% of the time on a healthy system. Fixed in
    # `app/reducer_health.py`. This debounce is still useful for genuine
    # single-tick blips; it just was not filtering what it thought it was.
    health_recheck_delay_sec: float = Field(
        15.0, alias="SUBSTRATE_RUNTIME_HEALTH_RECHECK_DELAY_SEC"
    )
    notify_base_url: str = Field("http://orion-athena-notify:7140", alias="NOTIFY_BASE_URL")
    notify_api_token: str | None = Field(None, alias="NOTIFY_API_TOKEN")

    # World-model publish tick: the first real producer for
    # orion:exec:request:WorldModelService (services/orion-world-model, PR
    # #1775/#1861). Default-off like every other tick in this file -- this is
    # a brand-new producer wiring an untrained-weights scaffold service, not a
    # decision to make this worker's output feed real cognition yet. See
    # services/orion-substrate-runtime/README.md "World-model publish tick"
    # for the full honesty split (which of the six feature groups are real
    # vs. explicitly zero-filled this patch).
    enable_world_model_publish_tick: bool = Field(
        False, alias="SUBSTRATE_WORLD_MODEL_PUBLISH_TICK_ENABLED"
    )
    world_model_publish_tick_interval_sec: float = Field(
        30.0, alias="SUBSTRATE_WORLD_MODEL_PUBLISH_TICK_INTERVAL_SEC"
    )
    world_model_request_channel: str = Field(
        "orion:exec:request:WorldModelService", alias="SUBSTRATE_WORLD_MODEL_REQUEST_CHANNEL"
    )
    # Feature-group dims. Deliberately this service's OWN env keys, not a
    # cross-service import of services/orion-world-model/app/settings.py
    # (CLAUDE.md section 5: do not reach into another service's internals).
    # Defaults mirror that service's own WM_DIM_* defaults exactly as of this
    # patch (services/orion-world-model/app/settings.py) so an out-of-the-box
    # deployment matches without operator action -- but this is a REAL
    # coupling, not a coincidence: orion-world-model's
    # trajectory_steps_to_tensors() (app/main.py) rejects any request where a
    # feature group's declared `dim` does not equal that service's configured
    # WM_DIM_<GROUP>. If an operator changes one side's dim, the other side's
    # env key must be changed too, in the same changeset -- nothing enforces
    # this automatically across the service boundary.
    # ge=1 on every dim below (review finding): WorldModelFeatureGroupV1.dim
    # (orion/schemas/world_model.py) is itself `Field(..., ge=1)`. Without a
    # matching floor here, a `0`/negative misconfiguration would pass
    # Settings validation cleanly, then raise pydantic.ValidationError inside
    # every single tick forever -- caught by _world_model_publish_tick's
    # broad except-Exception (fail-open by design for transient errors), so
    # a real misconfiguration would silently produce nothing but a repeating
    # ERROR log line rather than failing loudly once at startup the way a
    # bad config should. Defaults (32/16/16/32/8/512) are unaffected.
    world_model_dim_biometrics: int = Field(
        32, ge=1, alias="SUBSTRATE_WORLD_MODEL_DIM_BIOMETRICS"
    )
    world_model_dim_affect: int = Field(16, ge=1, alias="SUBSTRATE_WORLD_MODEL_DIM_AFFECT")
    world_model_dim_execution_context: int = Field(
        16, ge=1, alias="SUBSTRATE_WORLD_MODEL_DIM_EXECUTION_CONTEXT"
    )
    world_model_dim_memory_pointers: int = Field(
        32, ge=1, alias="SUBSTRATE_WORLD_MODEL_DIM_MEMORY_POINTERS"
    )
    world_model_dim_temporal: int = Field(8, ge=1, alias="SUBSTRATE_WORLD_MODEL_DIM_TEMPORAL")
    # See app/world_model_features.py's module docstring for why this is
    # NEVER hardcoded to a "corrected" value even though WM_DIM_VISION_
    # EMBEDDING=512 was never verified against a real deployed SigLIP2
    # profile as of this patch -- the assembly code compares the real
    # observed vector length to this configured value at publish time and
    # zero-fills + logs loudly on any mismatch, rather than guessing.
    world_model_dim_vision_embedding: int = Field(
        512, ge=1, alias="SUBSTRATE_WORLD_MODEL_DIM_VISION_EMBEDDING"
    )
    # Freshness floor for the cached vision embedding (review finding: the
    # first draft compared dim only, never age -- so a P2 listener outage
    # (this repo has a documented 21h vision-host outage precedent) would
    # have kept publishing vision_source="real" off an arbitrarily stale
    # vector forever, the exact "decayed value indistinguishable from real"
    # failure class CLAUDE.md's metric-quality-gate item 4 names). 120s = 4x
    # SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_INTERVAL_SEC's own 30s
    # default -- generous margin over one missed cycle, not a tight SLA.
    world_model_vision_embedding_max_age_sec: float = Field(
        120.0, ge=0, alias="SUBSTRATE_WORLD_MODEL_VISION_EMBEDDING_MAX_AGE_SEC"
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
