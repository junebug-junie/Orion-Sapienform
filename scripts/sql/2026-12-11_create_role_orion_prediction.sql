-- D1 swing 1: orion-prediction logs in as orion_prediction.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service's compose file used to copy the root superuser URL into POSTGRES_URI.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing1_role_sql.py keeps this file equal to the registry.
--
-- Membership: NOINHERIT, so this does nothing until the session runs SET ROLE.
-- orion-prediction's finding-bet grader sets the role to orion_readonly for that
-- one observable. Other connections stay on this role's own grants.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_prediction.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-prediction/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^PREDICTION_PG_DSN=postgresql://orion_prediction:([^@]+)@.*|\1|p' services/orion-prediction/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_prediction.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into PREDICTION_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_prediction') THEN
      RAISE EXCEPTION 'refused: role orion_prediction does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_prediction are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_prediction') THEN
      EXECUTE format('ALTER ROLE orion_prediction WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_prediction WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_prediction failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_prediction;
GRANT USAGE ON SCHEMA public TO orion_prediction;
GRANT orion_readonly TO orion_prediction;
GRANT SELECT ON public.chat_history_log TO orion_prediction;
GRANT SELECT ON public.chat_message TO orion_prediction;
GRANT SELECT ON public.closet_env_sample TO orion_prediction;
GRANT SELECT ON public.curiosity_finding_bet TO orion_prediction;
GRANT SELECT ON public.curiosity_finding_register TO orion_prediction;
GRANT SELECT ON public.curiosity_focus_request TO orion_prediction;
GRANT SELECT ON public.curiosity_run_outcomes TO orion_prediction;
GRANT SELECT ON public.energy_bill_actual TO orion_prediction;
GRANT SELECT ON public.energy_usage_interval TO orion_prediction;
GRANT SELECT ON public.episode_memory TO orion_prediction;
GRANT SELECT ON public.episode_memory_referent TO orion_prediction;
GRANT SELECT ON public.equilibrium_service_transitions TO orion_prediction;
GRANT SELECT ON public.gpu_pool_leases TO orion_prediction;
GRANT SELECT ON public.grammar_acts TO orion_prediction;
GRANT SELECT ON public.harness_turn_trace TO orion_prediction;
GRANT SELECT ON public.home_cooling_sample TO orion_prediction;
GRANT SELECT ON public.hub_attention_minute TO orion_prediction;
GRANT SELECT ON public.juniper_affective_state_log TO orion_prediction;
GRANT SELECT, INSERT ON public.mind_expectation TO orion_prediction;
GRANT SELECT, INSERT ON public.mind_expectation_result TO orion_prediction;
GRANT SELECT ON public.office_env_sample TO orion_prediction;
GRANT SELECT ON public.orion_ask TO orion_prediction;
GRANT SELECT ON public.orion_biometrics_cluster TO orion_prediction;
GRANT SELECT ON public.orion_biometrics_summary TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_act_chain_forecast TO orion_prediction;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.prediction_action_bet TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_bill_forecast TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_change_event TO orion_prediction;
GRANT SELECT, INSERT ON public.prediction_effect_estimate TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_exceedance TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_experiment TO orion_prediction;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.prediction_forecast TO orion_prediction;
GRANT SELECT, INSERT ON public.prediction_intervention TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_joint_surprise TO orion_prediction;
GRANT SELECT, INSERT ON public.prediction_model_run TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_reachable_forecast TO orion_prediction;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.prediction_shadow_forecast TO orion_prediction;
GRANT SELECT, INSERT ON public.prediction_turn_self_bet TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.prediction_weather_hourly TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.scout_look TO orion_prediction;
GRANT SELECT, INSERT ON public.scout_region_baseline TO orion_prediction;
GRANT SELECT ON public.self_answer_check TO orion_prediction;
GRANT SELECT, INSERT ON public.self_answer_check_reading TO orion_prediction;
GRANT SELECT, INSERT, UPDATE ON public.street_band_forecast TO orion_prediction;
GRANT SELECT ON public.substrate_system_one_appraisal TO orion_prediction;
GRANT SELECT ON public.temporal_self_event TO orion_prediction;
GRANT SELECT ON public.thought_decision TO orion_prediction;
GRANT SELECT ON public.vision_individual_sighting TO orion_prediction;
GRANT SELECT ON public.vision_percept_expectation TO orion_prediction;
GRANT SELECT ON public.vision_scene_inventory TO orion_prediction;
GRANT USAGE, SELECT ON SEQUENCE public.prediction_exceedance_exceedance_id_seq TO orion_prediction;
GRANT USAGE, SELECT ON SEQUENCE public.prediction_forecast_forecast_id_seq TO orion_prediction;
GRANT USAGE, SELECT ON SEQUENCE public.prediction_joint_surprise_joint_id_seq TO orion_prediction;
GRANT USAGE, SELECT ON SEQUENCE public.prediction_shadow_forecast_shadow_id_seq TO orion_prediction;
COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.chat_history_log, public.chat_message, public.closet_env_sample, public.curiosity_finding_bet, public.curiosity_finding_register, public.curiosity_focus_request, public.curiosity_run_outcomes, public.energy_bill_actual, public.energy_usage_interval, public.episode_memory, public.episode_memory_referent, public.equilibrium_service_transitions, public.gpu_pool_leases, public.grammar_acts, public.harness_turn_trace, public.home_cooling_sample, public.hub_attention_minute, public.juniper_affective_state_log, public.mind_expectation, public.mind_expectation_result, public.office_env_sample, public.orion_ask, public.orion_biometrics_cluster, public.orion_biometrics_summary, public.prediction_act_chain_forecast, public.prediction_action_bet, public.prediction_bill_forecast, public.prediction_change_event, public.prediction_effect_estimate, public.prediction_exceedance, public.prediction_experiment, public.prediction_forecast, public.prediction_intervention, public.prediction_joint_surprise, public.prediction_model_run, public.prediction_reachable_forecast, public.prediction_shadow_forecast, public.prediction_turn_self_bet, public.prediction_weather_hourly, public.scout_look, public.scout_region_baseline, public.self_answer_check, public.self_answer_check_reading, public.street_band_forecast, public.substrate_system_one_appraisal, public.temporal_self_event, public.thought_decision, public.vision_individual_sighting, public.vision_percept_expectation, public.vision_scene_inventory FROM orion_prediction;
--   REVOKE ALL ON SEQUENCE public.prediction_exceedance_exceedance_id_seq, public.prediction_forecast_forecast_id_seq, public.prediction_joint_surprise_joint_id_seq, public.prediction_shadow_forecast_shadow_id_seq FROM orion_prediction;
--   REVOKE USAGE ON SCHEMA public FROM orion_prediction;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_prediction;
--   DROP ROLE orion_prediction;
