-- D1 swing 4: orion-sql-writer logs in as orion_sql_writer.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service .env_example used to hold a Postgres superuser URL.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing4_role_sql.py keeps this file equal to the registry.
-- Hand-applied. This file does not create the role by itself.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_sql_writer.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-sql-writer/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^SQL_WRITER_PG_DSN=postgresql://orion_sql_writer:([^@]+)@.*|\1|p' services/orion-sql-writer/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_sql_writer.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into SQL_WRITER_PG_DSN in that .env first. Do not commit it. Do not print it.
--
-- Lost password: no data is lost. Write a new DSN into the .env, re-run command 2
-- (the ALTER ROLE path), then redeploy.
--
-- A failed CREATE/ALTER ROLE re-raises with the SQLSTATE only.

\set ON_ERROR_STOP on
-- No pw at all means grants only. A pw that is set but empty is a wrong .env, and is refused below.
\if :{?pw}
  \set pw_mode given
\else
  \set pw_mode none
  \set pw ''
\endif

BEGIN;

-- "IS NOT NULL" so psql prints t, not the verifier.
SELECT set_config('orion_d1.pw', :'pw', true) IS NOT NULL AS pw_received,
       set_config('orion_d1.pw_mode', :'pw_mode', true) AS pw_mode;

DO $$
DECLARE
  pw text := current_setting('orion_d1.pw');
BEGIN
  IF current_setting('orion_d1.pw_mode') = 'none' THEN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_sql_writer') THEN
      RAISE EXCEPTION 'refused: role orion_sql_writer does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_sql_writer are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_sql_writer') THEN
      EXECUTE format('ALTER ROLE orion_sql_writer WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_sql_writer WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_sql_writer failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_sql_writer;
GRANT USAGE ON SCHEMA public TO orion_sql_writer;

GRANT SELECT, INSERT, UPDATE ON public.act_downstream_use TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.action_outcomes TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.aitown_chat_history_log TO orion_sql_writer;
GRANT SELECT, INSERT ON public.attention_loop_outcome TO orion_sql_writer;
GRANT SELECT, INSERT ON public.body_roam_decision TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.bus_fallback_alert_state TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.bus_fallback_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.bus_tract TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.bus_traffic_rollup_5m TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.cabinet_ambient_spike TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.calibration_profile_audit TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.calibration_profiles TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.causal_geometry_snapshots TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_gpt_conversation TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_gpt_derived_example TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_gpt_import_run TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_gpt_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_gpt_message TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_history_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_message TO orion_sql_writer;
GRANT SELECT, INSERT ON public.chat_reply_refusal TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_response_feedback TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.chat_stance_belief_log TO orion_sql_writer;
GRANT SELECT ON public.chat_turn_path TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.claude_tool_call_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.closet_env_sample TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.cockpit_turn_sighting TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.cognition_traces TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.collapse_enrichment TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.collapse_mirror TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.curiosity_hop_reading TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.curiosity_peer_brief TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.dev_economics_ledger_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.doc_semantic_drift_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.dreams TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.embodied_action TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.embodied_body_event TO orion_sql_writer;
GRANT SELECT, INSERT ON public.embodied_roam_segment TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.endogenous_runtime_audit TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.endogenous_runtime_records TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_bill_actual TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_bill_forecast TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_cost_accrued TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_importer_status TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_reconcile TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_run_cost TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_stakes_snapshot TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.energy_usage_interval TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.equilibrium_service_transitions TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.evidence_units TO orion_sql_writer;
GRANT SELECT ON public.experience_use TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.external_room_messages TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.external_room_participants TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.field_goal_episode TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.field_goal_episode_artifact TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.gpu_pool_events TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.gpu_pool_state_history TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.grammar_acts TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.grammar_atoms TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.grammar_compactions TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.grammar_edges TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.grammar_events TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.grammar_projections TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.grammar_temporal_hops TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.grammar_traces TO orion_sql_writer;
GRANT SELECT ON public.hardware_watch_incident TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.harness_turn_trace TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.heartbeat_seat_rollup_5m TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.home_cooling_sample TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.journal_entries TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.journal_entry_index TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.juniper_affective_state_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.juniper_multimodal_affect_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.llm_call_usage TO orion_sql_writer;
GRANT SELECT, INSERT ON public.memory_hold_event TO orion_sql_writer;
GRANT SELECT, INSERT ON public.memory_mark TO orion_sql_writer;
GRANT SELECT, INSERT ON public.memory_mark_void TO orion_sql_writer;
GRANT SELECT, INSERT ON public.memory_use_reading TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.metacog_trigger TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.metacognition_enriched TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.metacognition_ticks TO orion_sql_writer;
GRANT SELECT, INSERT, DELETE ON public.mind_atlas_concept TO orion_sql_writer;
GRANT SELECT, INSERT, DELETE ON public.mind_atlas_contact TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.mind_atlas_window TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.mind_runs TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.notify_preferences TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.notify_receipts TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.notify_recipient_profiles TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.notify_requests TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.office_env_sample TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_ask TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_biometrics TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.orion_biometrics_cluster TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_biometrics_induction TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_biometrics_summary TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_disposition_naming TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_docker_call TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_energy_attribution_hourly TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_energy_hourly TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_host_reach_census TO orion_sql_writer;
GRANT SELECT, INSERT ON public.orion_ladder_watch_run TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_metacog TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.orion_metacognitive_trace TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_project TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_project_choice TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_project_idea TO orion_sql_writer;
GRANT SELECT, INSERT ON public.orion_someone_event TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.orion_turn_step TO orion_sql_writer;
GRANT SELECT, INSERT ON public.orion_want_event TO orion_sql_writer;
GRANT SELECT, INSERT ON public.orion_want_touch_mark TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.person TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.person_fact TO orion_sql_writer;
GRANT SELECT, INSERT ON public.person_join TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.person_link TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.physiology_state TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.power_intent_settled TO orion_sql_writer;
GRANT SELECT ON public.reading_durable_turn TO orion_sql_writer;
GRANT SELECT ON public.recall_telemetry TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.repair_pressure_appraisal_log TO orion_sql_writer;
GRANT SELECT ON public.retro_line TO orion_sql_writer;
GRANT SELECT ON public.retro_play_sessions TO orion_sql_writer;
GRANT SELECT ON public.reverie_visual_chain TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.self_concept_history TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.self_knowledge_items TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.self_sense_eval_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.self_signal_hour TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.self_signal_outcome_association TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.social_room_turns TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.spark_introspection_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.spark_telemetry TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_action_effect_posterior TO orion_sql_writer;
GRANT SELECT, INSERT, DELETE ON public.substrate_action_outcomes TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.substrate_active_node_pressure_projection TO orion_sql_writer;
GRANT SELECT ON public.substrate_attention_broadcast_log TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_attention_schema TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_durable_run_state TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.substrate_embodied_presence TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.substrate_node_biometrics_projection TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_organ_emissions TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.substrate_reduction_cursor TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.substrate_reduction_receipts TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.substrate_signal_control_cells TO orion_sql_writer;
GRANT SELECT, UPDATE ON public.substrate_world_action_episodes TO orion_sql_writer;
GRANT SELECT ON public.temporal_self_arc TO orion_sql_writer;
GRANT SELECT ON public.temporal_self_event TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.thought_decision TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.town_sim_prediction_score TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.town_sim_scene_resolved TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.transport_baseline_hourly TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_ask_picture_verdict TO orion_sql_writer;
GRANT SELECT ON public.vision_belief_check TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_crop_observation TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_events TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_handoff TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_handoff_cursor TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_handoff_hypothesis TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_handoff_street_outbox TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_individual TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_individual_pair_verdict TO orion_sql_writer;
GRANT SELECT, UPDATE ON public.vision_individual_reanchor TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_individual_sighting TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_individual_split TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_individuals_cursor TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_motion_story TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_motion_story_cursor TO orion_sql_writer;
GRANT SELECT, DELETE ON public.vision_motion_story_part_verdict TO orion_sql_writer;
GRANT SELECT, INSERT, DELETE ON public.vision_motion_story_parts TO orion_sql_writer;
GRANT SELECT ON public.vision_motion_story_verdict TO orion_sql_writer;
GRANT SELECT, DELETE ON public.vision_motion_story_verdict_source TO orion_sql_writer;
GRANT SELECT ON public.vision_name_correction TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_object_inventory TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_object_permanence_cursor TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_office_session TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_percept_expectation TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_person_attribution TO orion_sql_writer;
GRANT SELECT, INSERT, DELETE ON public.vision_person_bar TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_person_exemplar TO orion_sql_writer;
GRANT SELECT ON public.vision_picture_answer TO orion_sql_writer;
GRANT SELECT ON public.vision_presence_transition TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_rhythm_cursor TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_rollup TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_saved_delete_receipt TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_scene_inventory TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_unresolved TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.vision_visit_belief TO orion_sql_writer;
GRANT SELECT ON public.vision_who_card TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.want_ledger TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.whole_body_structure_hourly TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_article TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_article_cluster TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_claim TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_context_capsule TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_digest TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_digest_item TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_entity TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_event TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_hub_message TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_learning_delta TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_publish_status TO orion_sql_writer;
GRANT SELECT ON public.world_pulse_read_seed TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_run TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_situation_brief TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_situation_change TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_worth_reading TO orion_sql_writer;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_worth_watching TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.bus_fallback_alert_state_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.bus_fallback_log_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.closet_env_sample_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.dreams_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.endogenous_runtime_audit_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_bill_actual_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_bill_forecast_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_cost_accrued_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_importer_status_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_reconcile_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_run_cost_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_stakes_snapshot_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.energy_usage_interval_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.home_cooling_sample_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.office_env_sample_id_seq TO orion_sql_writer;
GRANT USAGE, SELECT ON SEQUENCE public.substrate_action_outcomes_id_seq TO orion_sql_writer;
COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.act_downstream_use, public.action_outcomes, public.aitown_chat_history_log, public.attention_loop_outcome, public.body_roam_decision, public.bus_fallback_alert_state, public.bus_fallback_log, public.bus_tract, public.bus_traffic_rollup_5m, public.cabinet_ambient_spike, public.calibration_profile_audit, public.calibration_profiles, public.causal_geometry_snapshots, public.chat_gpt_conversation, public.chat_gpt_derived_example, public.chat_gpt_import_run, public.chat_gpt_log, public.chat_gpt_message, public.chat_history_log, public.chat_message, public.chat_reply_refusal, public.chat_response_feedback, public.chat_stance_belief_log, public.chat_turn_path, public.claude_tool_call_log, public.closet_env_sample, public.cockpit_turn_sighting, public.cognition_traces, public.collapse_enrichment, public.collapse_mirror, public.curiosity_hop_reading, public.curiosity_peer_brief, public.dev_economics_ledger_log, public.doc_semantic_drift_log, public.dreams, public.embodied_action, public.embodied_body_event, public.embodied_roam_segment, public.endogenous_runtime_audit, public.endogenous_runtime_records, public.energy_bill_actual, public.energy_bill_forecast, public.energy_cost_accrued, public.energy_importer_status, public.energy_reconcile, public.energy_run_cost, public.energy_stakes_snapshot, public.energy_usage_interval, public.equilibrium_service_transitions, public.evidence_units, public.experience_use, public.external_room_messages, public.external_room_participants, public.field_goal_episode, public.field_goal_episode_artifact, public.gpu_pool_events, public.gpu_pool_state_history, public.grammar_acts, public.grammar_atoms, public.grammar_compactions, public.grammar_edges, public.grammar_events, public.grammar_projections, public.grammar_temporal_hops, public.grammar_traces, public.hardware_watch_incident, public.harness_turn_trace, public.heartbeat_seat_rollup_5m, public.home_cooling_sample, public.journal_entries, public.journal_entry_index, public.juniper_affective_state_log, public.juniper_multimodal_affect_log, public.llm_call_usage, public.memory_hold_event, public.memory_mark, public.memory_mark_void, public.memory_use_reading, public.metacog_trigger, public.metacognition_enriched, public.metacognition_ticks, public.mind_atlas_concept, public.mind_atlas_contact, public.mind_atlas_window, public.mind_runs, public.notify_preferences, public.notify_receipts, public.notify_recipient_profiles, public.notify_requests, public.office_env_sample, public.orion_ask, public.orion_biometrics, public.orion_biometrics_cluster, public.orion_biometrics_induction, public.orion_biometrics_summary, public.orion_disposition_naming, public.orion_docker_call, public.orion_energy_attribution_hourly, public.orion_energy_hourly, public.orion_host_reach_census, public.orion_ladder_watch_run, public.orion_metacog, public.orion_metacognitive_trace, public.orion_project, public.orion_project_choice, public.orion_project_idea, public.orion_someone_event, public.orion_turn_step, public.orion_want_event, public.orion_want_touch_mark, public.person, public.person_fact, public.person_join, public.person_link, public.physiology_state, public.power_intent_settled, public.reading_durable_turn, public.recall_telemetry, public.repair_pressure_appraisal_log, public.retro_line, public.retro_play_sessions, public.reverie_visual_chain, public.self_concept_history, public.self_knowledge_items, public.self_sense_eval_log, public.self_signal_hour, public.self_signal_outcome_association, public.social_room_turns, public.spark_introspection_log, public.spark_telemetry, public.substrate_action_effect_posterior, public.substrate_action_outcomes, public.substrate_active_node_pressure_projection, public.substrate_attention_broadcast_log, public.substrate_attention_schema, public.substrate_durable_run_state, public.substrate_embodied_presence, public.substrate_node_biometrics_projection, public.substrate_organ_emissions, public.substrate_reduction_cursor, public.substrate_reduction_receipts, public.substrate_signal_control_cells, public.substrate_world_action_episodes, public.temporal_self_arc, public.temporal_self_event, public.thought_decision, public.town_sim_prediction_score, public.town_sim_scene_resolved, public.transport_baseline_hourly, public.vision_ask_picture_verdict, public.vision_belief_check, public.vision_crop_observation, public.vision_events, public.vision_handoff, public.vision_handoff_cursor, public.vision_handoff_hypothesis, public.vision_handoff_street_outbox, public.vision_individual, public.vision_individual_pair_verdict, public.vision_individual_reanchor, public.vision_individual_sighting, public.vision_individual_split, public.vision_individuals_cursor, public.vision_motion_story, public.vision_motion_story_cursor, public.vision_motion_story_part_verdict, public.vision_motion_story_parts, public.vision_motion_story_verdict, public.vision_motion_story_verdict_source, public.vision_name_correction, public.vision_object_inventory, public.vision_object_permanence_cursor, public.vision_office_session, public.vision_percept_expectation, public.vision_person_attribution, public.vision_person_bar, public.vision_person_exemplar, public.vision_picture_answer, public.vision_presence_transition, public.vision_rhythm_cursor, public.vision_rollup, public.vision_saved_delete_receipt, public.vision_scene_inventory, public.vision_unresolved, public.vision_visit_belief, public.vision_who_card, public.want_ledger, public.whole_body_structure_hourly, public.world_pulse_article, public.world_pulse_article_cluster, public.world_pulse_claim, public.world_pulse_context_capsule, public.world_pulse_digest, public.world_pulse_digest_item, public.world_pulse_entity, public.world_pulse_event, public.world_pulse_hub_message, public.world_pulse_learning_delta, public.world_pulse_publish_status, public.world_pulse_read_seed, public.world_pulse_run, public.world_pulse_situation_brief, public.world_pulse_situation_change, public.world_pulse_worth_reading, public.world_pulse_worth_watching FROM orion_sql_writer;
--   REVOKE ALL ON SEQUENCE public.bus_fallback_alert_state_id_seq, public.bus_fallback_log_id_seq, public.closet_env_sample_id_seq, public.dreams_id_seq, public.endogenous_runtime_audit_id_seq, public.energy_bill_actual_id_seq, public.energy_bill_forecast_id_seq, public.energy_cost_accrued_id_seq, public.energy_importer_status_id_seq, public.energy_reconcile_id_seq, public.energy_run_cost_id_seq, public.energy_stakes_snapshot_id_seq, public.energy_usage_interval_id_seq, public.home_cooling_sample_id_seq, public.office_env_sample_id_seq, public.substrate_action_outcomes_id_seq FROM orion_sql_writer;
--   REVOKE USAGE ON SCHEMA public FROM orion_sql_writer;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_sql_writer;
--   DROP ROLE orion_sql_writer;
