-- D1 swing 4: orion-hub logs in as orion_hub.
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
--   cat scripts/sql/2026-12-11_create_role_orion_hub.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-hub/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^HUB_PG_DSN=postgresql://orion_hub:([^@]+)@.*|\1|p' services/orion-hub/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_hub.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into HUB_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_hub') THEN
      RAISE EXCEPTION 'refused: role orion_hub does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_hub are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_hub') THEN
      EXECUTE format('ALTER ROLE orion_hub WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_hub WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_hub failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_hub;
GRANT USAGE ON SCHEMA orion_scope TO orion_hub;
GRANT USAGE ON SCHEMA public TO orion_hub;

GRANT SELECT ON orion_scope.act_downstream_use TO orion_hub;
GRANT SELECT ON orion_scope.act_links TO orion_hub;
GRANT SELECT ON orion_scope.attention_loop_outcome TO orion_hub;
GRANT SELECT ON orion_scope.cockpit_turn_sighting TO orion_hub;
GRANT SELECT ON orion_scope.cognition_trace_otel TO orion_hub;
GRANT SELECT ON orion_scope.curiosity_question_ask TO orion_hub;
GRANT SELECT ON orion_scope.curiosity_run_outcomes TO orion_hub;
GRANT SELECT ON orion_scope.dream_day TO orion_hub;
GRANT SELECT ON orion_scope.experience_shown_shuffle TO orion_hub;
GRANT SELECT ON orion_scope.exploration_work TO orion_hub;
GRANT SELECT ON orion_scope.gpu_pool_leases TO orion_hub;
GRANT SELECT ON orion_scope.grammar_acts TO orion_hub;
GRANT SELECT ON orion_scope.harness_turn_trace TO orion_hub;
GRANT SELECT ON orion_scope.juniper_card_words TO orion_hub;
GRANT SELECT ON orion_scope.juniper_guess TO orion_hub;
GRANT SELECT ON orion_scope.memory_concept_relation_decisions TO orion_hub;
GRANT SELECT ON orion_scope.memory_crystallizations TO orion_hub;
GRANT SELECT ON orion_scope.mind_run_phase TO orion_hub;
GRANT SELECT ON orion_scope.model_call_budget_event TO orion_hub;
GRANT SELECT ON orion_scope.model_call_budget_refusal TO orion_hub;
GRANT SELECT ON orion_scope.model_call_budget_status TO orion_hub;
GRANT SELECT ON orion_scope.orion_day_correction TO orion_hub;
GRANT SELECT ON orion_scope.orion_self_test TO orion_hub;
GRANT SELECT ON orion_scope.orion_self_test_draw TO orion_hub;
GRANT SELECT ON orion_scope.personality_choice TO orion_hub;
GRANT SELECT ON orion_scope.personality_evidence TO orion_hub;
GRANT SELECT ON orion_scope.reading_comparison TO orion_hub;
GRANT SELECT ON orion_scope.scout_look TO orion_hub;
GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_hub;
GRANT SELECT ON orion_scope.temporal_self_event TO orion_hub;
GRANT SELECT ON orion_scope.thought_decision TO orion_hub;
GRANT SELECT ON orion_scope.vision_belief_check TO orion_hub;
GRANT SELECT ON orion_scope.vision_individual TO orion_hub;
GRANT SELECT ON orion_scope.vision_individual_pair_verdict TO orion_hub;
GRANT SELECT ON orion_scope.vision_naming_answer TO orion_hub;
GRANT SELECT ON orion_scope.vision_visit_belief TO orion_hub;
GRANT SELECT ON orion_scope.want_act_reach TO orion_hub;
GRANT SELECT ON public.aitown_chat_history_log TO orion_hub;
GRANT SELECT, INSERT ON public.attention_loop_outcome TO orion_hub;
GRANT SELECT ON public.attention_salience_trace TO orion_hub;
GRANT SELECT ON public.attention_win_offered TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.body_change_review_event TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.body_operator_request TO orion_hub;
GRANT SELECT ON public.body_place TO orion_hub;
GRANT SELECT ON public.body_place_refused TO orion_hub;
GRANT SELECT ON public.body_place_route TO orion_hub;
GRANT SELECT ON public.body_roam_decision TO orion_hub;
GRANT SELECT ON public.bus_tract TO orion_hub;
GRANT SELECT ON public.cabinet_ambient_spike TO orion_hub;
GRANT SELECT ON public.causal_geometry_snapshots TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.chat_autopilot_line TO orion_hub;
GRANT SELECT ON public.chat_history_log TO orion_hub;
GRANT SELECT ON public.chat_stance_belief_log TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.chat_turn_path TO orion_hub;
GRANT SELECT ON public.claude_tool_call_log TO orion_hub;
GRANT SELECT ON public.closet_env_sample TO orion_hub;
GRANT SELECT ON public.cockpit_turn_sighting TO orion_hub;
GRANT SELECT, INSERT ON public.curiosity_finding_bet TO orion_hub;
REVOKE UPDATE ON public.curiosity_finding_bet FROM orion_hub;
GRANT UPDATE ("returned_at", "returned_prior_ids", "returned_run_id") ON public.curiosity_finding_bet TO orion_hub;
GRANT SELECT, INSERT ON public.curiosity_finding_register TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.curiosity_focus_request TO orion_hub;
GRANT SELECT ON public.curiosity_hop_reading TO orion_hub;
GRANT SELECT, INSERT ON public.curiosity_novelty_corpus TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.curiosity_offer_decisions TO orion_hub;
GRANT SELECT, INSERT ON public.curiosity_offer_plans TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.curiosity_run_outcomes TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.curiosity_self_questions TO orion_hub;
GRANT SELECT ON public.dev_economics_ledger_log TO orion_hub;
GRANT SELECT ON public.dream_cycle TO orion_hub;
GRANT SELECT ON public.dream_day TO orion_hub;
GRANT SELECT, UPDATE ON public.dream_hypothesis TO orion_hub;
GRANT SELECT ON public.dreams TO orion_hub;
GRANT SELECT ON public.durable_admission_runs TO orion_hub;
GRANT SELECT ON public.durable_resource_events TO orion_hub;
GRANT SELECT ON public.durable_run_workflow TO orion_hub;
GRANT SELECT ON public.embodied_action TO orion_hub;
GRANT SELECT ON public.embodied_body_event TO orion_hub;
GRANT SELECT ON public.embodied_roam_segment TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.emergence_invitation TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.emergence_moment_hidden TO orion_hub;
GRANT SELECT ON public.emergence_projector_run TO orion_hub;
GRANT SELECT ON public.emergence_sighting TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.emergence_unlock TO orion_hub;
GRANT SELECT, INSERT ON public.endogenous_outreach_decisions TO orion_hub;
GRANT SELECT ON public.energy_bill_actual TO orion_hub;
GRANT SELECT ON public.energy_cost_accrued TO orion_hub;
GRANT SELECT ON public.energy_importer_status TO orion_hub;
GRANT SELECT ON public.energy_reconcile TO orion_hub;
GRANT SELECT ON public.energy_stakes_snapshot TO orion_hub;
GRANT SELECT ON public.energy_usage_interval TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.episode_memory TO orion_hub;
GRANT SELECT, INSERT ON public.episode_memory_event TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.episode_memory_evidence TO orion_hub;
GRANT SELECT ON public.episode_memory_referent TO orion_hub;
GRANT SELECT, UPDATE ON public.eval_label_review_item TO orion_hub;
GRANT SELECT, UPDATE ON public.eval_label_review_state TO orion_hub;
GRANT SELECT ON public.experience_shown TO orion_hub;
GRANT SELECT ON public.experience_use TO orion_hub;
GRANT SELECT ON public.exploration_finding TO orion_hub;
GRANT SELECT, INSERT ON public.explore_talk_tick_log TO orion_hub;
GRANT SELECT ON public.external_room_messages TO orion_hub;
GRANT SELECT ON public.field_dominance_run TO orion_hub;
GRANT SELECT ON public.field_goal_episode TO orion_hub;
GRANT SELECT ON public.gpu_pool_events TO orion_hub;
GRANT SELECT ON public.grammar_acts TO orion_hub;
GRANT SELECT ON public.grammar_atoms TO orion_hub;
GRANT SELECT ON public.grammar_compactions TO orion_hub;
GRANT SELECT ON public.grammar_edges TO orion_hub;
GRANT SELECT ON public.grammar_events TO orion_hub;
GRANT SELECT ON public.grammar_projections TO orion_hub;
GRANT SELECT ON public.grammar_temporal_hops TO orion_hub;
GRANT SELECT ON public.grammar_traces TO orion_hub;
GRANT SELECT ON public.harness_turn_trace TO orion_hub;
GRANT SELECT ON public.home_cooling_sample TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.hub_attention_minute TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.hub_spoken_continuer TO orion_hub;
GRANT SELECT ON public.journal_entries TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.juniper_guess TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.juniper_taken_back_ask_day TO orion_hub;
GRANT SELECT, INSERT ON public.juniper_taken_back_key TO orion_hub;
GRANT SELECT, INSERT ON public.juniper_taken_back_mark TO orion_hub;
GRANT SELECT, INSERT ON public.juniper_taken_back_question TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.memory_card_edges TO orion_hub;
GRANT SELECT, INSERT ON public.memory_card_history TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.memory_cards TO orion_hub;
GRANT SELECT, INSERT ON public.memory_concept_relation_decisions TO orion_hub;
GRANT SELECT ON public.memory_consolidation_windows TO orion_hub;
GRANT SELECT, INSERT ON public.memory_crystallization_claims TO orion_hub;
GRANT SELECT, INSERT ON public.memory_crystallization_history TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.memory_crystallization_links TO orion_hub;
GRANT SELECT, INSERT ON public.memory_crystallization_retrieval_events TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.memory_crystallization_sources TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.memory_crystallizations TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.memory_graph_suggest_drafts TO orion_hub;
GRANT SELECT ON public.memory_page_fold_attempt TO orion_hub;
GRANT SELECT ON public.memory_page_fold_guard TO orion_hub;
GRANT SELECT, INSERT ON public.memory_page_read TO orion_hub;
GRANT SELECT, INSERT ON public.memory_page_review TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.memory_page_status TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.memory_page_veto TO orion_hub;
GRANT SELECT, INSERT ON public.mind_answer TO orion_hub;
GRANT SELECT ON public.mind_atlas_concept TO orion_hub;
GRANT SELECT ON public.mind_atlas_contact TO orion_hub;
GRANT SELECT ON public.mind_atlas_window TO orion_hub;
GRANT SELECT, INSERT ON public.mind_change TO orion_hub;
GRANT SELECT ON public.mind_expectation TO orion_hub;
GRANT SELECT ON public.mind_expectation_result TO orion_hub;
GRANT SELECT ON public.mind_runs TO orion_hub;
GRANT SELECT ON public.notify_requests TO orion_hub;
GRANT SELECT ON public.office_env_sample TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_ask TO orion_hub;
GRANT SELECT ON public.orion_biometrics_cluster TO orion_hub;
GRANT SELECT ON public.orion_biometrics_induction TO orion_hub;
GRANT SELECT ON public.orion_biometrics_summary TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_consult TO orion_hub;
GRANT SELECT, INSERT ON public.orion_consult_turn TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_day_correction TO orion_hub;
GRANT SELECT, UPDATE ON public.orion_day_letter TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.orion_dev_arc_roundup TO orion_hub;
GRANT SELECT ON public.orion_docker_call TO orion_hub;
GRANT SELECT ON public.orion_energy_hourly TO orion_hub;
GRANT SELECT ON public.orion_host_reach_census TO orion_hub;
GRANT SELECT, INSERT ON public.orion_letter_input TO orion_hub;
GRANT SELECT ON public.orion_metacog TO orion_hub;
GRANT SELECT ON public.orion_need_reach TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_paint_notice TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_project TO orion_hub;
GRANT SELECT ON public.orion_project_choice TO orion_hub;
GRANT SELECT ON public.orion_project_idea TO orion_hub;
GRANT SELECT ON public.orion_project_session TO orion_hub;
GRANT SELECT, INSERT ON public.orion_project_step TO orion_hub;
GRANT SELECT ON public.orion_pursuit TO orion_hub;
GRANT SELECT ON public.orion_pursuit_moment TO orion_hub;
GRANT SELECT ON public.orion_pursuit_step TO orion_hub;
GRANT SELECT ON public.orion_pursuit_turn TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_review_keepup_switch TO orion_hub;
GRANT SELECT, INSERT ON public.orion_schema_fingerprints TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_self_test TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_self_test_draw TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_session_thread TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_session_turn TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_shown_choice TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_shown_desk TO orion_hub;
GRANT SELECT, INSERT ON public.orion_shown_run TO orion_hub;
GRANT SELECT ON public.orion_someone_event TO orion_hub;
GRANT SELECT ON public.orion_turn_step TO orion_hub;
GRANT SELECT ON public.orion_want_event TO orion_hub;
GRANT SELECT ON public.orion_want_offer TO orion_hub;
GRANT SELECT ON public.orion_want_touch TO orion_hub;
GRANT SELECT ON public.orion_want_touch_mark TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_with_you TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_with_you_event TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.person TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.person_fact TO orion_hub;
GRANT SELECT, INSERT ON public.person_join TO orion_hub;
GRANT SELECT ON public.person_link TO orion_hub;
GRANT SELECT ON public.personality_choice TO orion_hub;
GRANT SELECT ON public.prediction_effect_estimate TO orion_hub;
GRANT SELECT ON public.prediction_exceedance TO orion_hub;
GRANT SELECT ON public.prediction_turn_self_bet TO orion_hub;
GRANT SELECT ON public.prediction_weather_hourly TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.prime_gate_email TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.prime_gate_event TO orion_hub;
GRANT SELECT, INSERT ON public.reading_document_snapshot TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.reading_durable_turn TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.reading_resonance TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_line TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_play_sessions TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_sitting TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_watch_change_hist TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_watch_floor TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_watch_look TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.retro_watch_preference TO orion_hub;
GRANT SELECT ON public.reverie_question TO orion_hub;
GRANT SELECT ON public.reverie_visual_artifact TO orion_hub;
GRANT SELECT ON public.reverie_visual_attempt TO orion_hub;
GRANT SELECT ON public.reverie_visual_chain TO orion_hub;
GRANT SELECT ON public.rhythm_clock_measure TO orion_hub;
GRANT SELECT, INSERT ON public.self_answer_check TO orion_hub;
REVOKE UPDATE ON public.self_answer_check FROM orion_hub;
GRANT UPDATE ("retired_at") ON public.self_answer_check TO orion_hub;
GRANT SELECT ON public.self_answer_check_reading TO orion_hub;
GRANT SELECT, UPDATE ON public.self_concept_history TO orion_hub;
GRANT SELECT ON public.self_knowledge_items TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.self_now_sitting TO orion_hub;
GRANT SELECT ON public.self_sense_eval_log TO orion_hub;
GRANT SELECT ON public.substrate_active_node_pressure_projection TO orion_hub;
GRANT SELECT ON public.substrate_attention_broadcast_projection TO orion_hub;
GRANT SELECT ON public.substrate_attention_frames TO orion_hub;
GRANT SELECT ON public.substrate_attention_schema TO orion_hub;
GRANT SELECT ON public.substrate_attention_self_model TO orion_hub;
GRANT SELECT ON public.substrate_brain_frame_log TO orion_hub;
GRANT SELECT ON public.substrate_codebase_delta_log TO orion_hub;
GRANT SELECT ON public.substrate_codebase_mass_baseline TO orion_hub;
GRANT SELECT ON public.substrate_durable_run_state TO orion_hub;
GRANT SELECT ON public.substrate_embodied_presence TO orion_hub;
GRANT SELECT ON public.substrate_endogenous_curiosity_candidates TO orion_hub;
GRANT SELECT ON public.substrate_episode_summaries TO orion_hub;
GRANT SELECT ON public.substrate_execution_trajectory_projection TO orion_hub;
GRANT SELECT ON public.substrate_field_state TO orion_hub;
GRANT SELECT ON public.substrate_goal_provenance_streak TO orion_hub;
GRANT SELECT, INSERT ON public.substrate_graph_journal TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_hub_presence TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_mutation_active_surface TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_adoption TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_apply_block TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_cognitive_draft TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_cognitive_proposal_draft TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_cognitive_review TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_cognitive_stance_note TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_decision TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_pressure TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_proposal TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_queue TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_recall_canary_judgment TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_recall_canary_review_artifact TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_recall_canary_run TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_recall_production_candidate_review TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_recall_shadow_eval_run TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_recall_strategy_profile TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_rollback TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_signal TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_mutation_trial TO orion_hub;
GRANT SELECT ON public.substrate_node_biometrics_projection TO orion_hub;
GRANT SELECT ON public.substrate_node_prediction_error_history TO orion_hub;
GRANT SELECT ON public.substrate_node_signal_history TO orion_hub;
GRANT SELECT ON public.substrate_organ_emissions TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.substrate_policy_active_scope TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.substrate_policy_audit TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.substrate_policy_profile TO orion_hub;
GRANT SELECT ON public.substrate_reduction_receipts TO orion_hub;
GRANT SELECT ON public.substrate_reverie_chain TO orion_hub;
GRANT SELECT ON public.substrate_reverie_refractory TO orion_hub;
GRANT SELECT ON public.substrate_reverie_thought TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.substrate_review_queue_item TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_review_telemetry TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.substrate_runtime_control_surface TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.substrate_runtime_control_surface_history TO orion_hub;
GRANT SELECT ON public.substrate_transport_bus_projection TO orion_hub;
GRANT SELECT ON public.temporal_self_arc TO orion_hub;
GRANT SELECT ON public.temporal_self_day TO orion_hub;
GRANT SELECT, INSERT ON public.temporal_self_event TO orion_hub;
GRANT SELECT ON public.thought_decision TO orion_hub;
GRANT SELECT ON public.understanding_claim TO orion_hub;
GRANT SELECT ON public.understanding_miss TO orion_hub;
GRANT SELECT ON public.understanding_miss_answer TO orion_hub;
GRANT SELECT ON public.understanding_version TO orion_hub;
GRANT SELECT ON public.vision_ask_picture_verdict TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.vision_belief_check TO orion_hub;
GRANT SELECT ON public.vision_crop_observation TO orion_hub;
GRANT SELECT ON public.vision_events TO orion_hub;
GRANT SELECT ON public.vision_handoff TO orion_hub;
GRANT SELECT ON public.vision_handoff_street_outbox TO orion_hub;
GRANT SELECT ON public.vision_individual TO orion_hub;
GRANT SELECT ON public.vision_individual_pair_verdict TO orion_hub;
GRANT SELECT ON public.vision_individual_sighting TO orion_hub;
GRANT SELECT ON public.vision_individuals_cursor TO orion_hub;
GRANT SELECT, UPDATE ON public.vision_motion_story TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_motion_story_part_verdict TO orion_hub;
GRANT SELECT ON public.vision_motion_story_parts TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_motion_story_verdict TO orion_hub;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vision_motion_story_verdict_source TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.vision_name_correction TO orion_hub;
GRANT SELECT, UPDATE ON public.vision_office_session TO orion_hub;
GRANT SELECT ON public.vision_percept_expectation TO orion_hub;
GRANT SELECT ON public.vision_person_attribution TO orion_hub;
GRANT SELECT ON public.vision_person_exemplar TO orion_hub;
GRANT SELECT, INSERT, DELETE ON public.vision_picture_answer TO orion_hub;
GRANT SELECT ON public.vision_presence_transition TO orion_hub;
GRANT SELECT ON public.vision_rollup TO orion_hub;
GRANT SELECT ON public.vision_scene_inventory TO orion_hub;
GRANT SELECT ON public.vision_unresolved TO orion_hub;
GRANT SELECT ON public.vision_visit_belief TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.vision_who_card TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.vision_who_told TO orion_hub;
GRANT SELECT ON public.want_ledger TO orion_hub;
GRANT SELECT ON public.whole_body_structure_hourly TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_line_state TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_meeting TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_page TO orion_hub;
GRANT SELECT, INSERT ON public.wonder_rival TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_sitting TO orion_hub;
GRANT SELECT, INSERT ON public.wonder_stand TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_thread TO orion_hub;
GRANT SELECT, INSERT ON public.wonder_turn TO orion_hub;
GRANT SELECT ON public.world_pulse_article TO orion_hub;
GRANT SELECT ON public.world_pulse_digest TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.world_pulse_read_seed TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.worldview_last_words TO orion_hub;
GRANT USAGE, SELECT ON SEQUENCE public.orion_session_turn_seq_seq TO orion_hub;
COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON orion_scope.act_downstream_use, orion_scope.act_links, orion_scope.attention_loop_outcome, orion_scope.cockpit_turn_sighting, orion_scope.cognition_trace_otel, orion_scope.curiosity_question_ask, orion_scope.curiosity_run_outcomes, orion_scope.dream_day, orion_scope.experience_shown_shuffle, orion_scope.exploration_work, orion_scope.gpu_pool_leases, orion_scope.grammar_acts, orion_scope.harness_turn_trace, orion_scope.juniper_card_words, orion_scope.juniper_guess, orion_scope.memory_concept_relation_decisions, orion_scope.memory_crystallizations, orion_scope.mind_run_phase, orion_scope.model_call_budget_event, orion_scope.model_call_budget_refusal, orion_scope.model_call_budget_status, orion_scope.orion_day_correction, orion_scope.orion_self_test, orion_scope.orion_self_test_draw, orion_scope.personality_choice, orion_scope.personality_evidence, orion_scope.reading_comparison, orion_scope.scout_look, orion_scope.substrate_action_outcomes, orion_scope.temporal_self_event, orion_scope.thought_decision, orion_scope.vision_belief_check, orion_scope.vision_individual, orion_scope.vision_individual_pair_verdict, orion_scope.vision_naming_answer, orion_scope.vision_visit_belief, orion_scope.want_act_reach, public.aitown_chat_history_log, public.attention_loop_outcome, public.attention_salience_trace, public.attention_win_offered, public.body_change_review_event, public.body_operator_request, public.body_place, public.body_place_refused, public.body_place_route, public.body_roam_decision, public.bus_tract, public.cabinet_ambient_spike, public.causal_geometry_snapshots, public.chat_autopilot_line, public.chat_history_log, public.chat_stance_belief_log, public.chat_turn_path, public.claude_tool_call_log, public.closet_env_sample, public.cockpit_turn_sighting, public.curiosity_finding_bet, public.curiosity_finding_register, public.curiosity_focus_request, public.curiosity_hop_reading, public.curiosity_novelty_corpus, public.curiosity_offer_decisions, public.curiosity_offer_plans, public.curiosity_run_outcomes, public.curiosity_self_questions, public.dev_economics_ledger_log, public.dream_cycle, public.dream_day, public.dream_hypothesis, public.dreams, public.durable_admission_runs, public.durable_resource_events, public.durable_run_workflow, public.embodied_action, public.embodied_body_event, public.embodied_roam_segment, public.emergence_invitation, public.emergence_moment_hidden, public.emergence_projector_run, public.emergence_sighting, public.emergence_unlock, public.endogenous_outreach_decisions, public.energy_bill_actual, public.energy_cost_accrued, public.energy_importer_status, public.energy_reconcile, public.energy_stakes_snapshot, public.energy_usage_interval, public.episode_memory, public.episode_memory_event, public.episode_memory_evidence, public.episode_memory_referent, public.eval_label_review_item, public.eval_label_review_state, public.experience_shown, public.experience_use, public.exploration_finding, public.explore_talk_tick_log, public.external_room_messages, public.field_dominance_run, public.field_goal_episode, public.gpu_pool_events, public.grammar_acts, public.grammar_atoms, public.grammar_compactions, public.grammar_edges, public.grammar_events, public.grammar_projections, public.grammar_temporal_hops, public.grammar_traces, public.harness_turn_trace, public.home_cooling_sample, public.hub_attention_minute, public.hub_spoken_continuer, public.journal_entries, public.juniper_guess, public.juniper_taken_back_ask_day, public.juniper_taken_back_key, public.juniper_taken_back_mark, public.juniper_taken_back_question, public.memory_card_edges, public.memory_card_history, public.memory_cards, public.memory_concept_relation_decisions, public.memory_consolidation_windows, public.memory_crystallization_claims, public.memory_crystallization_history, public.memory_crystallization_links, public.memory_crystallization_retrieval_events, public.memory_crystallization_sources, public.memory_crystallizations, public.memory_graph_suggest_drafts, public.memory_page_fold_attempt, public.memory_page_fold_guard, public.memory_page_read, public.memory_page_review, public.memory_page_status, public.memory_page_veto, public.mind_answer, public.mind_atlas_concept, public.mind_atlas_contact, public.mind_atlas_window, public.mind_change, public.mind_expectation, public.mind_expectation_result, public.mind_runs, public.notify_requests, public.office_env_sample, public.orion_ask, public.orion_biometrics_cluster, public.orion_biometrics_induction, public.orion_biometrics_summary, public.orion_consult, public.orion_consult_turn, public.orion_day_correction, public.orion_day_letter, public.orion_dev_arc_roundup, public.orion_docker_call, public.orion_energy_hourly, public.orion_host_reach_census, public.orion_letter_input, public.orion_metacog, public.orion_need_reach, public.orion_paint_notice, public.orion_project, public.orion_project_choice, public.orion_project_idea, public.orion_project_session, public.orion_project_step, public.orion_pursuit, public.orion_pursuit_moment, public.orion_pursuit_step, public.orion_pursuit_turn, public.orion_review_keepup_switch, public.orion_schema_fingerprints, public.orion_self_test, public.orion_self_test_draw, public.orion_session_thread, public.orion_session_turn, public.orion_shown_choice, public.orion_shown_desk, public.orion_shown_run, public.orion_someone_event, public.orion_turn_step, public.orion_want_event, public.orion_want_offer, public.orion_want_touch, public.orion_want_touch_mark, public.orion_with_you, public.orion_with_you_event, public.person, public.person_fact, public.person_join, public.person_link, public.personality_choice, public.prediction_effect_estimate, public.prediction_exceedance, public.prediction_turn_self_bet, public.prediction_weather_hourly, public.prime_gate_email, public.prime_gate_event, public.reading_document_snapshot, public.reading_durable_turn, public.reading_resonance, public.retro_line, public.retro_play_sessions, public.retro_sitting, public.retro_watch_change_hist, public.retro_watch_floor, public.retro_watch_look, public.retro_watch_preference, public.reverie_question, public.reverie_visual_artifact, public.reverie_visual_attempt, public.reverie_visual_chain, public.rhythm_clock_measure, public.self_answer_check, public.self_answer_check_reading, public.self_concept_history, public.self_knowledge_items, public.self_now_sitting, public.self_sense_eval_log, public.substrate_active_node_pressure_projection, public.substrate_attention_broadcast_projection, public.substrate_attention_frames, public.substrate_attention_schema, public.substrate_attention_self_model, public.substrate_brain_frame_log, public.substrate_codebase_delta_log, public.substrate_codebase_mass_baseline, public.substrate_durable_run_state, public.substrate_embodied_presence, public.substrate_endogenous_curiosity_candidates, public.substrate_episode_summaries, public.substrate_execution_trajectory_projection, public.substrate_field_state, public.substrate_goal_provenance_streak, public.substrate_graph_journal, public.substrate_hub_presence, public.substrate_mutation_active_surface, public.substrate_mutation_adoption, public.substrate_mutation_apply_block, public.substrate_mutation_cognitive_draft, public.substrate_mutation_cognitive_proposal_draft, public.substrate_mutation_cognitive_review, public.substrate_mutation_cognitive_stance_note, public.substrate_mutation_decision, public.substrate_mutation_pressure, public.substrate_mutation_proposal, public.substrate_mutation_queue, public.substrate_mutation_recall_canary_judgment, public.substrate_mutation_recall_canary_review_artifact, public.substrate_mutation_recall_canary_run, public.substrate_mutation_recall_production_candidate_review, public.substrate_mutation_recall_shadow_eval_run, public.substrate_mutation_recall_strategy_profile, public.substrate_mutation_rollback, public.substrate_mutation_signal, public.substrate_mutation_trial, public.substrate_node_biometrics_projection, public.substrate_node_prediction_error_history, public.substrate_node_signal_history, public.substrate_organ_emissions, public.substrate_policy_active_scope, public.substrate_policy_audit, public.substrate_policy_profile, public.substrate_reduction_receipts, public.substrate_reverie_chain, public.substrate_reverie_refractory, public.substrate_reverie_thought, public.substrate_review_queue_item, public.substrate_review_telemetry, public.substrate_runtime_control_surface, public.substrate_runtime_control_surface_history, public.substrate_transport_bus_projection, public.temporal_self_arc, public.temporal_self_day, public.temporal_self_event, public.thought_decision, public.understanding_claim, public.understanding_miss, public.understanding_miss_answer, public.understanding_version, public.vision_ask_picture_verdict, public.vision_belief_check, public.vision_crop_observation, public.vision_events, public.vision_handoff, public.vision_handoff_street_outbox, public.vision_individual, public.vision_individual_pair_verdict, public.vision_individual_sighting, public.vision_individuals_cursor, public.vision_motion_story, public.vision_motion_story_part_verdict, public.vision_motion_story_parts, public.vision_motion_story_verdict, public.vision_motion_story_verdict_source, public.vision_name_correction, public.vision_office_session, public.vision_percept_expectation, public.vision_person_attribution, public.vision_person_exemplar, public.vision_picture_answer, public.vision_presence_transition, public.vision_rollup, public.vision_scene_inventory, public.vision_unresolved, public.vision_visit_belief, public.vision_who_card, public.vision_who_told, public.want_ledger, public.whole_body_structure_hourly, public.wonder_line_state, public.wonder_meeting, public.wonder_page, public.wonder_rival, public.wonder_sitting, public.wonder_stand, public.wonder_thread, public.wonder_turn, public.world_pulse_article, public.world_pulse_digest, public.world_pulse_read_seed, public.worldview_last_words FROM orion_hub;
--   REVOKE ALL ON SEQUENCE public.orion_session_turn_seq_seq FROM orion_hub;
--   REVOKE USAGE ON SCHEMA orion_scope, public FROM orion_hub;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_hub;
--   DROP ROLE orion_hub;
