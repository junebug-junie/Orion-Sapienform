-- Column names and exact types of every source table the Temporal Self chronicle reads, taken
-- read-only from the live conjourney database on 2026-10-10 (information_schema + format_type).
-- Constraints and indexes are dropped on purpose: the replay eval loads cut-down fixture rows.
-- ORION-MIGRATION-NOT-A-MIGRATION: eval fixture, never applied to a real database.
CREATE TABLE IF NOT EXISTS attention_loop_outcome (outcome_id text, loop_id text, theme_key text, verdict text, actor text, note text, salience_at_close double precision, weights_version text, features_at_close jsonb, created_at timestamp with time zone, enqueued_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS attention_salience_trace (trace_id text, loop_id text, theme_key text, description text, correlation_id text, salience double precision, weights_version text, scope text, features jsonb, created_at timestamp with time zone, enqueued_at timestamp with time zone, why_it_matters text, target_type text);
CREATE TABLE IF NOT EXISTS cabinet_ambient_spike (spike_id character varying, correlation_id character varying, node character varying, "timestamp" timestamp with time zone, created_at timestamp with time zone, activity double precision, rms double precision, peak double precision, activity_threshold double precision, consecutive_ticks integer, source_service character varying, source_node character varying);
CREATE TABLE IF NOT EXISTS chat_history_log (id character varying, correlation_id character varying, source character varying, prompt text, response text, user_id character varying, session_id character varying, spark_meta jsonb, memory_status character varying, memory_tier character varying, memory_reason character varying, thought_process text, client_meta jsonb, llm_uncertainty_source character varying, llm_mean_logprob double precision, llm_min_logprob double precision, llm_mean_top1_margin double precision, llm_low_margin_token_count integer, llm_low_logprob_token_count integer, llm_unstable_span_count integer, llm_uncertainty_available boolean, created_at timestamp without time zone, response_identity text, reply_turn_id text, speaker text, speaker_basis text, door text);
CREATE TABLE IF NOT EXISTS curiosity_offer_decisions (run_id text, decided_at timestamp with time zone, arm text, value_arm_propensity double precision, offered jsonb, stale_offered jsonb, material_ids jsonb, constants jsonb, turn_snapshot jsonb, turn_started_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS curiosity_run_outcomes (run_id text, completed_at timestamp with time zone, turn_ok boolean, realized_nats double precision, unknown_reason text, n_tested integer, n_moved integer, n_formed integer, n_moved_untested integer, n_unattributed integer, n_invalid_confidence integer, per_prior jsonb, revision_agreement double precision);
CREATE TABLE IF NOT EXISTS dream_cycle (cycle_id text, trigger text, status text, started_at timestamp with time zone, ended_at timestamp with time zone, pressure double precision, replay_count integer, hypothesis_count integer, no_link_count integer, unparseable_count integer, llm_failures integer, compaction_delta_id text, cycle_json jsonb, enqueued_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS dream_hypothesis (hypothesis_id text, cycle_id text, arm text, claim text, why text, ref_a text, ref_b text, created_at timestamp with time zone, expires_at timestamp with time zone, offered_at timestamp with time zone, offered_run_id text);
CREATE TABLE IF NOT EXISTS episode_memory (memory_id uuid, episode_id text, purpose text, voice text, channel text, statement text, occurred_at timestamp with time zone, stakes text, stakes_reason text, confirmation_state text, confirmation_loop_id text, strength real, half_life_days real, last_reinforced_at timestamp with time zone, reinforcement_count integer, due_after timestamp with time zone, expires_at timestamp with time zone, status text, supersedes_memory_id uuid, model_route text, prompt_version text, run_id text, created_at timestamp with time zone, updated_at timestamp with time zone);
-- memory_episode / dream_day / reading_turn / prime_thought / intention_close all read grammar_acts
-- (dream stamp join is issue #4514). Columns match the live shape the chronicle selects.
CREATE TABLE IF NOT EXISTS grammar_acts (
  act_id text,
  trace_id text,
  level text,
  actor text,
  verb text,
  object_ref text,
  correlation_id text,
  opened_at timestamp with time zone,
  outcome_value double precision,
  outcome_note text,
  surprise_nats double precision,
  surprise_kind text,
  test_before text,
  closed_at timestamp with time zone,
  created_at timestamp with time zone,
  updated_at timestamp with time zone
);
CREATE TABLE IF NOT EXISTS field_dominance_run (run_id text, target_id text, target_kind text, started_at timestamp with time zone, ended_at timestamp with time zone, tick_count integer, min_streak_at_run integer, first_source_attention_frame_id text, last_source_attention_frame_id text, left_censored boolean);
CREATE TABLE IF NOT EXISTS gpu_pool_events (event_id character varying, created_at timestamp with time zone, generated_at timestamp with time zone, event character varying, lease_id character varying, holder character varying, work_class character varying, priority character varying, role character varying, cards json, turn_correlation_id character varying, attempt integer, waited_ms double precision, held_ms double precision, reason character varying, detail json);
CREATE TABLE IF NOT EXISTS memory_consolidation_windows (memory_window_id text, status text, turn_correlation_ids jsonb, phase_change_at_close text, consolidation_status text, draft_id text, created_at timestamp with time zone, closed_at timestamp with time zone, source_platform text, close_reason text, boundary_score_at_close double precision);
CREATE TABLE IF NOT EXISTS metacog_trigger (id character varying, correlation_id character varying, trigger_kind character varying, reason text, zen_state character varying, pressure double precision, window_sec integer, frame_refs jsonb, signal_refs jsonb, upstream jsonb, "timestamp" timestamp without time zone);
CREATE TABLE IF NOT EXISTS orion_biometrics_cluster (id character varying, correlation_id character varying, observed_at timestamp with time zone, created_at timestamp with time zone, pdu_watts double precision, chassis_watts double precision, gpu_watts_total double precision, cpu_watts_total double precision, gpu_count double precision, "constraint" character varying, peak_pressure double precision, peak_pressure_channel character varying, peak_pressure_node character varying, role_weights jsonb, pressures jsonb, headroom jsonb, composites jsonb, sources jsonb, measurements jsonb, measurements_missing jsonb, measurements_proxied jsonb, nodes_absent jsonb, measurements_by_node jsonb);
CREATE TABLE IF NOT EXISTS orion_biometrics_summary (id character varying, "timestamp" character varying, node character varying, service_name character varying, service_version character varying, pressures jsonb, headroom jsonb, composites jsonb, "constraint" character varying, telemetry_error_rate double precision, measurements jsonb);
CREATE TABLE IF NOT EXISTS orion_metacog (id character varying, event_id character varying, correlation_id character varying, "timestamp" character varying, environment character varying, trigger_kind character varying, trigger_reason text, summary text, mantra text, severity character varying, touches jsonb, snapshot_kind character varying, is_causally_dense boolean, epistemic_status character varying, visibility character varying, redaction_level character varying, source_service character varying, source_node character varying, what_changed jsonb, state jsonb, causal_density jsonb, provenance jsonb, tags jsonb);
CREATE TABLE IF NOT EXISTS reverie_visual_attempt (dispatch_id text, need_id text, attempt_id text, started_at timestamp with time zone, retry_after timestamp with time zone, outcome text, request_json jsonb, result_json jsonb, stage_json jsonb);
CREATE TABLE IF NOT EXISTS reverie_visual_chain (chain_id text, created_at timestamp with time zone, theme_key text, terminal_reason text, ema_salience double precision, prior_description text, chain_json jsonb, stored_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS substrate_action_outcomes (id bigint, dispatch_id text, dispatch_frame_id text, feedback_frame_id text, dispatch_kind text, target_id text, signal_id text, direction text, observed_at timestamp with time zone, created_at timestamp with time zone, baseline double precision, observed_after double precision, observed_delta double precision, predicted_delta double precision, prediction_error double precision, surprise_nats double precision, posterior_mean double precision, posterior_variance double precision, posterior_n integer, co_predictors integer, latency_ms double precision, claim_upheld boolean, arm text, baseline_bin smallint, frame_dispatch_count integer, surprise_kind text);
CREATE TABLE IF NOT EXISTS substrate_attention_broadcast_log (log_id text, generated_at timestamp with time zone, projection_json jsonb, created_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS substrate_attention_schema (entry_id character varying, created_at timestamp with time zone, generated_at timestamp with time zone, process character varying, correlation_id character varying, attended_id character varying, attended_label character varying, attention_reason character varying, reason_narrative text, narrative_kind character varying, confidence double precision, confidence_basis character varying, predicted_next text);
CREATE TABLE IF NOT EXISTS substrate_reverie_chain (chain_id text, created_at timestamp with time zone, theme_key text, terminal_reason text, ema_salience double precision, committed_proposal_id text, chain_json jsonb, stored_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS substrate_reverie_thought (thought_id text, correlation_id text, created_at timestamp with time zone, salience double precision, interpretation text, thought_json jsonb, stored_at timestamp with time zone, expectation text, expectation_checkable_by timestamp with time zone, expectation_verdict text, expectation_scored_at timestamp with time zone);
CREATE TABLE IF NOT EXISTS vision_events (event_id character varying, event_type character varying, narrative text, entities jsonb, tags jsonb, confidence double precision, salience double precision, evidence_refs jsonb, correlation_id character varying, created_at timestamp with time zone, stream_id text);

-- rhythm_measure reads the daily clock census (Layer A1). The columns the chronicle selects; live constraints are
-- in services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql and _v2.sql.
CREATE TABLE IF NOT EXISTS rhythm_clock_measure (
  clock_id text,
  window_start timestamp with time zone,
  window_end timestamp with time zone,
  window_length_sec double precision,
  rate_period_sec double precision,
  median_tick_gap_sec double precision,
  spread double precision,
  last_event_phase double precision,
  load_holds_ge_10m integer,
  burst boolean,
  skip_reason text,
  source_first_tick_at timestamp with time zone,
  source_coverage_sec double precision,
  phase_carried_from timestamp with time zone
);
