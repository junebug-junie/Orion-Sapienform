-- D1 swing 1: orion-durable-runs logs in as orion_durable_runs.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service's compose file used to copy the root superuser URL into POSTGRES_URI.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing1_role_sql.py keeps this file equal to the registry.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_durable_runs.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-durable-runs/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^DURABLE_RUNS_PG_DSN=postgresql://orion_durable_runs:([^@]+)@.*|\1|p' services/orion-durable-runs/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_durable_runs.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into DURABLE_RUNS_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_durable_runs') THEN
      RAISE EXCEPTION 'refused: role orion_durable_runs does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_durable_runs are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_durable_runs') THEN
      EXECUTE format('ALTER ROLE orion_durable_runs WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_durable_runs WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_durable_runs failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_durable_runs;
GRANT USAGE ON SCHEMA public TO orion_durable_runs;

GRANT SELECT ON public.act_downstream_use TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.act_links TO orion_durable_runs;
GRANT SELECT, INSERT ON public.attention_contest_gap TO orion_durable_runs;
GRANT SELECT, INSERT ON public.attention_loop_outcome TO orion_durable_runs;
GRANT SELECT ON public.attention_salience_trace TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.attention_test_progress TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.attention_win_offer TO orion_durable_runs;
GRANT SELECT, UPDATE ON public.body_change_review_event TO orion_durable_runs;
GRANT SELECT ON public.body_roam_decision TO orion_durable_runs;
GRANT SELECT ON public.bus_traffic_rollup_5m TO orion_durable_runs;
GRANT SELECT ON public.cabinet_ambient_spike TO orion_durable_runs;
GRANT SELECT ON public.causal_geometry_snapshots TO orion_durable_runs;
GRANT SELECT ON public.chat_autopilot_line TO orion_durable_runs;
GRANT SELECT ON public.chat_history_log TO orion_durable_runs;
GRANT SELECT ON public.chat_turn_path TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.checkpoint_blobs TO orion_durable_runs;
GRANT SELECT ON public.checkpoint_migrations TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.checkpoint_writes TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.checkpoints TO orion_durable_runs;
GRANT SELECT ON public.closet_env_sample TO orion_durable_runs;
GRANT SELECT ON public.cockpit_turn_sighting TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.curiosity_compaction TO orion_durable_runs;
GRANT SELECT ON public.curiosity_finding_bet TO orion_durable_runs;
GRANT SELECT ON public.curiosity_focus_request TO orion_durable_runs;
GRANT SELECT ON public.curiosity_offer_decisions TO orion_durable_runs;
GRANT SELECT ON public.curiosity_run_outcomes TO orion_durable_runs;
GRANT SELECT ON public.dev_economics_ledger_log TO orion_durable_runs;
GRANT SELECT ON public.dream_cycle TO orion_durable_runs;
GRANT SELECT, INSERT ON public.dream_day TO orion_durable_runs;
GRANT SELECT ON public.dream_hypothesis TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.durable_admission_runs TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.durable_resource_events TO orion_durable_runs;
GRANT SELECT ON public.durable_run_workflow TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.durable_runner_open_runs TO orion_durable_runs;
GRANT SELECT ON public.embodied_action TO orion_durable_runs;
GRANT SELECT ON public.embodied_body_event TO orion_durable_runs;
GRANT SELECT ON public.embodied_roam_segment TO orion_durable_runs;
GRANT SELECT, INSERT ON public.emergence_projector_run TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.emergence_sighting TO orion_durable_runs;
GRANT SELECT ON public.emergence_unlock TO orion_durable_runs;
GRANT SELECT ON public.endogenous_outreach_decisions TO orion_durable_runs;
GRANT SELECT ON public.energy_cost_accrued TO orion_durable_runs;
GRANT SELECT ON public.energy_run_cost TO orion_durable_runs;
GRANT SELECT, INSERT ON public.episode_distill_run TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.episode_memory TO orion_durable_runs;
GRANT SELECT, INSERT ON public.episode_memory_event TO orion_durable_runs;
GRANT SELECT, INSERT ON public.episode_memory_evidence TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.episode_memory_referent TO orion_durable_runs;
GRANT SELECT, INSERT ON public.experience_blind_window TO orion_durable_runs;
GRANT SELECT, INSERT ON public.experience_edge TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.experience_shown TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.experience_shown_shuffle TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.experience_use TO orion_durable_runs;
GRANT SELECT ON public.exploration_finding TO orion_durable_runs;
GRANT SELECT ON public.external_room_messages TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.feeling_daily_rollup TO orion_durable_runs;
GRANT SELECT ON public.field_dominance_run TO orion_durable_runs;
GRANT SELECT ON public.field_goal_episode TO orion_durable_runs;
GRANT SELECT ON public.gpu_pool_events TO orion_durable_runs;
GRANT SELECT ON public.gpu_pool_leases TO orion_durable_runs;
GRANT SELECT ON public.gpu_pool_orion_shed TO orion_durable_runs;
GRANT SELECT ON public.gpu_pool_state_history TO orion_durable_runs;
GRANT SELECT ON public.grammar_acts TO orion_durable_runs;
GRANT SELECT ON public.harness_turn_trace TO orion_durable_runs;
GRANT SELECT, INSERT ON public.integration_measure TO orion_durable_runs;
GRANT SELECT, INSERT ON public.intent_head_start TO orion_durable_runs;
GRANT SELECT ON public.journal_entries TO orion_durable_runs;
GRANT SELECT ON public.llm_call_usage TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.look_back_open TO orion_durable_runs;
GRANT SELECT ON public.memory_consolidation_windows TO orion_durable_runs;
GRANT SELECT ON public.memory_crystallizations TO orion_durable_runs;
GRANT SELECT ON public.memory_episode_shadow TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.memory_page_birth_dry_run TO orion_durable_runs;
GRANT SELECT, INSERT ON public.memory_page_fold_attempt TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.memory_page_fold_guard TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.memory_page_fold_tick TO orion_durable_runs;
GRANT SELECT, INSERT ON public.memory_page_read TO orion_durable_runs;
GRANT SELECT ON public.memory_page_review TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.memory_page_status TO orion_durable_runs;
GRANT SELECT ON public.memory_page_veto TO orion_durable_runs;
GRANT SELECT ON public.memory_supersede_eval_run TO orion_durable_runs;
GRANT SELECT, INSERT ON public.memory_supersede_run TO orion_durable_runs;
GRANT SELECT, INSERT ON public.memory_tension_shadow TO orion_durable_runs;
GRANT SELECT ON public.memory_use_reading TO orion_durable_runs;
GRANT SELECT ON public.metacog_trigger TO orion_durable_runs;
GRANT SELECT, INSERT ON public.mind_answer TO orion_durable_runs;
GRANT SELECT ON public.mind_change TO orion_durable_runs;
GRANT SELECT ON public.mind_expectation TO orion_durable_runs;
GRANT SELECT ON public.mind_expectation_result TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.model_call_budget_event TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.model_call_budget_refusal TO orion_durable_runs;
GRANT SELECT ON public.notify_requests TO orion_durable_runs;
GRANT SELECT ON public.office_env_sample TO orion_durable_runs;
GRANT SELECT ON public.orion_ask TO orion_durable_runs;
GRANT SELECT ON public.orion_biometrics_cluster TO orion_durable_runs;
GRANT SELECT ON public.orion_biometrics_summary TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_day_letter TO orion_durable_runs;
GRANT SELECT ON public.orion_disposition_naming TO orion_durable_runs;
GRANT SELECT ON public.orion_energy_attribution_hourly TO orion_durable_runs;
GRANT SELECT ON public.orion_energy_hourly TO orion_durable_runs;
GRANT SELECT ON public.orion_letter_input TO orion_durable_runs;
REVOKE UPDATE ON public.orion_letter_input FROM orion_durable_runs;
GRANT UPDATE ("used_by_letter_date") ON public.orion_letter_input TO orion_durable_runs;
GRANT SELECT ON public.orion_metacog TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_need_reach TO orion_durable_runs;
REVOKE UPDATE ON public.orion_need_reach FROM orion_durable_runs;
GRANT UPDATE ("quiet_at") ON public.orion_need_reach TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_need_refusal TO orion_durable_runs;
REVOKE UPDATE ON public.orion_need_refusal FROM orion_durable_runs;
GRANT UPDATE ("last_at", "passes") ON public.orion_need_refusal TO orion_durable_runs;
GRANT SELECT ON public.orion_project TO orion_durable_runs;
GRANT SELECT ON public.orion_project_idea TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.orion_project_session TO orion_durable_runs;
GRANT SELECT ON public.orion_project_step TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.orion_pursuit TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_pursuit_moment TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_pursuit_step TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.orion_pursuit_trail_read TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.orion_pursuit_turn TO orion_durable_runs;
GRANT SELECT ON public.orion_someone_event TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_someone_offer TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_want_draw TO orion_durable_runs;
GRANT SELECT ON public.orion_want_event TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_want_offer TO orion_durable_runs;
GRANT SELECT, INSERT ON public.orion_want_touch TO orion_durable_runs;
GRANT SELECT ON public.orion_want_touch_mark TO orion_durable_runs;
GRANT SELECT ON public.orion_with_you TO orion_durable_runs;
GRANT SELECT ON public.orion_with_you_event TO orion_durable_runs;
GRANT SELECT ON public.person TO orion_durable_runs;
GRANT SELECT ON public.person_fact TO orion_durable_runs;
GRANT SELECT ON public.person_link TO orion_durable_runs;
GRANT SELECT, INSERT ON public.personality_choice TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.personality_cursor TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.personality_disposition TO orion_durable_runs;
GRANT SELECT, INSERT ON public.personality_evidence TO orion_durable_runs;
GRANT SELECT, INSERT ON public.personality_juniper_verdict TO orion_durable_runs;
GRANT SELECT, INSERT ON public.personality_weight_history TO orion_durable_runs;
GRANT SELECT, INSERT ON public.physiology_need_relief TO orion_durable_runs;
GRANT SELECT ON public.physiology_state TO orion_durable_runs;
GRANT SELECT ON public.prediction_action_bet TO orion_durable_runs;
GRANT SELECT ON public.prediction_bill_forecast TO orion_durable_runs;
GRANT SELECT ON public.prediction_effect_estimate TO orion_durable_runs;
GRANT SELECT ON public.prediction_exceedance TO orion_durable_runs;
GRANT SELECT ON public.prediction_forecast TO orion_durable_runs;
GRANT SELECT ON public.prediction_joint_surprise TO orion_durable_runs;
GRANT SELECT ON public.prediction_reachable_forecast TO orion_durable_runs;
GRANT SELECT ON public.prediction_turn_self_bet TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.prime_agenda_item TO orion_durable_runs;
GRANT INSERT ON public.prime_choice_value TO orion_durable_runs;
GRANT SELECT, INSERT ON public.prime_picture_arm TO orion_durable_runs;
GRANT SELECT, INSERT ON public.prime_position_arm TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.prime_presence_event TO orion_durable_runs;
GRANT SELECT, INSERT ON public.prime_presence_switch TO orion_durable_runs;
GRANT SELECT, INSERT ON public.prime_self_arm TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.prime_surprise_read TO orion_durable_runs;
GRANT SELECT, INSERT ON public.prime_thought_attention TO orion_durable_runs;
GRANT SELECT, UPDATE ON public.reading_resonance TO orion_durable_runs;
GRANT SELECT ON public.recall_telemetry TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.referent_alias TO orion_durable_runs;
GRANT SELECT ON public.retro_play_sessions TO orion_durable_runs;
GRANT SELECT ON public.retro_sitting TO orion_durable_runs;
GRANT SELECT ON public.retro_watch_look TO orion_durable_runs;
GRANT SELECT ON public.reverie_question TO orion_durable_runs;
GRANT SELECT ON public.reverie_visual_attempt TO orion_durable_runs;
GRANT SELECT ON public.reverie_visual_chain TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.rhythm_clock_measure TO orion_durable_runs;
GRANT SELECT ON public.scout_look TO orion_durable_runs;
GRANT SELECT ON public.self_concept_history TO orion_durable_runs;
GRANT SELECT ON public.self_now_sitting TO orion_durable_runs;
GRANT SELECT ON public.street_band_forecast TO orion_durable_runs;
GRANT SELECT, INSERT ON public.substrate_action_effect_posterior TO orion_durable_runs;
GRANT SELECT, INSERT ON public.substrate_action_outcomes TO orion_durable_runs;
GRANT SELECT ON public.substrate_attention_broadcast_log TO orion_durable_runs;
GRANT SELECT ON public.substrate_attention_frames TO orion_durable_runs;
GRANT SELECT ON public.substrate_attention_schema TO orion_durable_runs;
GRANT SELECT ON public.substrate_durable_run_state TO orion_durable_runs;
GRANT SELECT ON public.substrate_endogenous_curiosity_candidates TO orion_durable_runs;
GRANT SELECT ON public.substrate_field_state TO orion_durable_runs;
GRANT SELECT, INSERT ON public.substrate_graph_journal TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.substrate_self_monitor_history TO orion_durable_runs;
GRANT SELECT, INSERT ON public.substrate_signal_control_cells TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.substrate_world_action_episodes TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.temporal_self_arc TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.temporal_self_cursor TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.temporal_self_day TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.temporal_self_event TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.temporal_self_projection TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.temporal_self_state TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_claim TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_grader_check TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_miss TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_miss_answer TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_reply TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_version TO orion_durable_runs;
GRANT SELECT, INSERT ON public.understanding_version_grade TO orion_durable_runs;
GRANT SELECT ON public.vision_events TO orion_durable_runs;
GRANT SELECT ON public.vision_handoff TO orion_durable_runs;
GRANT SELECT ON public.vision_handoff_street_outbox TO orion_durable_runs;
GRANT SELECT ON public.vision_motion_story TO orion_durable_runs;
GRANT SELECT ON public.vision_motion_story_verdict TO orion_durable_runs;
GRANT SELECT ON public.vision_name_correction TO orion_durable_runs;
GRANT SELECT ON public.vision_office_session TO orion_durable_runs;
GRANT SELECT ON public.vision_percept_expectation TO orion_durable_runs;
GRANT SELECT ON public.vision_presence_transition TO orion_durable_runs;
GRANT SELECT ON public.vision_scene_inventory TO orion_durable_runs;
GRANT SELECT ON public.vision_visit_belief TO orion_durable_runs;
GRANT SELECT ON public.vision_who_told TO orion_durable_runs;
GRANT SELECT ON public.want_ledger TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.wiki_graduate_dry_run TO orion_durable_runs;
GRANT SELECT ON public.wonder_meeting TO orion_durable_runs;
GRANT SELECT ON public.wonder_sitting TO orion_durable_runs;
GRANT SELECT ON public.wonder_stand TO orion_durable_runs;
GRANT SELECT ON public.wonder_thread TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.working_context_snapshot TO orion_durable_runs;
GRANT SELECT ON public.world_pulse_read_seed TO orion_durable_runs;
GRANT SELECT ON public.world_pulse_run TO orion_durable_runs;
GRANT USAGE, SELECT ON SEQUENCE public.substrate_action_outcomes_id_seq TO orion_durable_runs;
COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.act_downstream_use, public.act_links, public.attention_contest_gap, public.attention_loop_outcome, public.attention_salience_trace, public.attention_test_progress, public.attention_win_offer, public.body_change_review_event, public.body_roam_decision, public.bus_traffic_rollup_5m, public.cabinet_ambient_spike, public.causal_geometry_snapshots, public.chat_autopilot_line, public.chat_history_log, public.chat_turn_path, public.checkpoint_blobs, public.checkpoint_migrations, public.checkpoint_writes, public.checkpoints, public.closet_env_sample, public.cockpit_turn_sighting, public.curiosity_compaction, public.curiosity_finding_bet, public.curiosity_focus_request, public.curiosity_offer_decisions, public.curiosity_run_outcomes, public.dev_economics_ledger_log, public.dream_cycle, public.dream_day, public.dream_hypothesis, public.durable_admission_runs, public.durable_resource_events, public.durable_run_workflow, public.durable_runner_open_runs, public.embodied_action, public.embodied_body_event, public.embodied_roam_segment, public.emergence_projector_run, public.emergence_sighting, public.emergence_unlock, public.endogenous_outreach_decisions, public.energy_cost_accrued, public.energy_run_cost, public.episode_distill_run, public.episode_memory, public.episode_memory_event, public.episode_memory_evidence, public.episode_memory_referent, public.experience_blind_window, public.experience_edge, public.experience_shown, public.experience_shown_shuffle, public.experience_use, public.exploration_finding, public.external_room_messages, public.feeling_daily_rollup, public.field_dominance_run, public.field_goal_episode, public.gpu_pool_events, public.gpu_pool_leases, public.gpu_pool_orion_shed, public.gpu_pool_state_history, public.grammar_acts, public.harness_turn_trace, public.integration_measure, public.intent_head_start, public.journal_entries, public.llm_call_usage, public.look_back_open, public.memory_consolidation_windows, public.memory_crystallizations, public.memory_episode_shadow, public.memory_page_birth_dry_run, public.memory_page_fold_attempt, public.memory_page_fold_guard, public.memory_page_fold_tick, public.memory_page_read, public.memory_page_review, public.memory_page_status, public.memory_page_veto, public.memory_supersede_eval_run, public.memory_supersede_run, public.memory_tension_shadow, public.memory_use_reading, public.metacog_trigger, public.mind_answer, public.mind_change, public.mind_expectation, public.mind_expectation_result, public.model_call_budget_event, public.model_call_budget_refusal, public.notify_requests, public.office_env_sample, public.orion_ask, public.orion_biometrics_cluster, public.orion_biometrics_summary, public.orion_day_letter, public.orion_disposition_naming, public.orion_energy_attribution_hourly, public.orion_energy_hourly, public.orion_letter_input, public.orion_metacog, public.orion_need_reach, public.orion_need_refusal, public.orion_project, public.orion_project_idea, public.orion_project_session, public.orion_project_step, public.orion_pursuit, public.orion_pursuit_moment, public.orion_pursuit_step, public.orion_pursuit_trail_read, public.orion_pursuit_turn, public.orion_someone_event, public.orion_someone_offer, public.orion_want_draw, public.orion_want_event, public.orion_want_offer, public.orion_want_touch, public.orion_want_touch_mark, public.orion_with_you, public.orion_with_you_event, public.person, public.person_fact, public.person_link, public.personality_choice, public.personality_cursor, public.personality_disposition, public.personality_evidence, public.personality_juniper_verdict, public.personality_weight_history, public.physiology_need_relief, public.physiology_state, public.prediction_action_bet, public.prediction_bill_forecast, public.prediction_effect_estimate, public.prediction_exceedance, public.prediction_forecast, public.prediction_joint_surprise, public.prediction_reachable_forecast, public.prediction_turn_self_bet, public.prime_agenda_item, public.prime_choice_value, public.prime_picture_arm, public.prime_position_arm, public.prime_presence_event, public.prime_presence_switch, public.prime_self_arm, public.prime_surprise_read, public.prime_thought_attention, public.reading_resonance, public.recall_telemetry, public.referent_alias, public.retro_play_sessions, public.retro_sitting, public.retro_watch_look, public.reverie_question, public.reverie_visual_attempt, public.reverie_visual_chain, public.rhythm_clock_measure, public.scout_look, public.self_concept_history, public.self_now_sitting, public.street_band_forecast, public.substrate_action_effect_posterior, public.substrate_action_outcomes, public.substrate_attention_broadcast_log, public.substrate_attention_frames, public.substrate_attention_schema, public.substrate_durable_run_state, public.substrate_endogenous_curiosity_candidates, public.substrate_field_state, public.substrate_graph_journal, public.substrate_self_monitor_history, public.substrate_signal_control_cells, public.substrate_world_action_episodes, public.temporal_self_arc, public.temporal_self_cursor, public.temporal_self_day, public.temporal_self_event, public.temporal_self_projection, public.temporal_self_state, public.understanding_claim, public.understanding_grader_check, public.understanding_miss, public.understanding_miss_answer, public.understanding_reply, public.understanding_version, public.understanding_version_grade, public.vision_events, public.vision_handoff, public.vision_handoff_street_outbox, public.vision_motion_story, public.vision_motion_story_verdict, public.vision_name_correction, public.vision_office_session, public.vision_percept_expectation, public.vision_presence_transition, public.vision_scene_inventory, public.vision_visit_belief, public.vision_who_told, public.want_ledger, public.wiki_graduate_dry_run, public.wonder_meeting, public.wonder_sitting, public.wonder_stand, public.wonder_thread, public.working_context_snapshot, public.world_pulse_read_seed, public.world_pulse_run FROM orion_durable_runs;
--   REVOKE ALL ON SEQUENCE public.substrate_action_outcomes_id_seq FROM orion_durable_runs;
--   REVOKE USAGE ON SCHEMA public FROM orion_durable_runs;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_durable_runs;
--   DROP ROLE orion_durable_runs;
