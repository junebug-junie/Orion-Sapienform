-- D1 swing 3: orion-cortex-exec logs in as orion_cortex_exec.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service .env_example used to hold a Postgres superuser URL.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing3_role_sql.py keeps this file equal to the registry.
-- Hand-applied. This file does not create the role by itself.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-cortex-exec/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^CORTEX_EXEC_PG_DSN=postgresql://orion_cortex_exec:([^@]+)@.*|\1|p' services/orion-cortex-exec/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into CORTEX_EXEC_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_cortex_exec') THEN
      RAISE EXCEPTION 'refused: role orion_cortex_exec does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_cortex_exec are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_cortex_exec') THEN
      EXECUTE format('ALTER ROLE orion_cortex_exec WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_cortex_exec WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_cortex_exec failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_cortex_exec;
GRANT USAGE ON SCHEMA orion_scope TO orion_cortex_exec;
GRANT USAGE ON SCHEMA public TO orion_cortex_exec;

GRANT SELECT ON orion_scope.temporal_self_event TO orion_cortex_exec;
GRANT SELECT ON public.action_outcomes TO orion_cortex_exec;
GRANT SELECT, INSERT ON public.attention_salience_trace TO orion_cortex_exec;
GRANT SELECT ON public.calibration_profile_audit TO orion_cortex_exec;
GRANT SELECT, INSERT, UPDATE ON public.calibration_profiles TO orion_cortex_exec;
GRANT SELECT ON public.chat_history_log TO orion_cortex_exec;
GRANT SELECT ON public.endogenous_runtime_audit TO orion_cortex_exec;
GRANT SELECT ON public.endogenous_runtime_records TO orion_cortex_exec;
GRANT SELECT ON public.gpu_pool_events TO orion_cortex_exec;
GRANT SELECT ON public.journal_entries TO orion_cortex_exec;
GRANT SELECT ON public.memory_page_status TO orion_cortex_exec;
GRANT SELECT ON public.office_env_sample TO orion_cortex_exec;
GRANT SELECT ON public.orion_ask TO orion_cortex_exec;
GRANT SELECT ON public.orion_biometrics_induction TO orion_cortex_exec;
GRANT SELECT ON public.orion_biometrics_summary TO orion_cortex_exec;
GRANT SELECT ON public.reverie_question TO orion_cortex_exec;
GRANT SELECT ON public.self_concept_history TO orion_cortex_exec;
GRANT SELECT ON public.substrate_active_node_pressure_projection TO orion_cortex_exec;
GRANT SELECT ON public.substrate_attention_broadcast_projection TO orion_cortex_exec;
GRANT SELECT ON public.substrate_attention_schema TO orion_cortex_exec;
GRANT SELECT ON public.substrate_embodied_presence TO orion_cortex_exec;
GRANT SELECT ON public.substrate_endogenous_curiosity_candidates TO orion_cortex_exec;
GRANT SELECT ON public.substrate_episode_summaries TO orion_cortex_exec;
GRANT SELECT ON public.substrate_execution_trajectory_projection TO orion_cortex_exec;
GRANT SELECT ON public.substrate_field_state TO orion_cortex_exec;
GRANT SELECT ON public.substrate_transport_bus_projection TO orion_cortex_exec;
GRANT SELECT ON public.vision_events TO orion_cortex_exec;
GRANT SELECT ON public.vision_individual TO orion_cortex_exec;
GRANT SELECT ON public.vision_individual_sighting TO orion_cortex_exec;
GRANT SELECT ON public.vision_individuals_cursor TO orion_cortex_exec;
GRANT SELECT ON public.vision_motion_story TO orion_cortex_exec;
GRANT SELECT ON public.vision_motion_story_verdict TO orion_cortex_exec;
GRANT SELECT ON public.vision_name_correction TO orion_cortex_exec;
GRANT SELECT ON public.vision_office_session TO orion_cortex_exec;
GRANT SELECT ON public.vision_percept_expectation TO orion_cortex_exec;
GRANT SELECT ON public.vision_person_attribution TO orion_cortex_exec;
GRANT SELECT ON public.vision_rollup TO orion_cortex_exec;
GRANT SELECT ON public.vision_scene_inventory TO orion_cortex_exec;
GRANT SELECT ON public.vision_unresolved TO orion_cortex_exec;
GRANT SELECT ON public.vision_visit_belief TO orion_cortex_exec;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON orion_scope.temporal_self_event, public.action_outcomes, public.attention_salience_trace, public.calibration_profile_audit, public.calibration_profiles, public.chat_history_log, public.endogenous_runtime_audit, public.endogenous_runtime_records, public.gpu_pool_events, public.journal_entries, public.memory_page_status, public.office_env_sample, public.orion_ask, public.orion_biometrics_induction, public.orion_biometrics_summary, public.reverie_question, public.self_concept_history, public.substrate_active_node_pressure_projection, public.substrate_attention_broadcast_projection, public.substrate_attention_schema, public.substrate_embodied_presence, public.substrate_endogenous_curiosity_candidates, public.substrate_episode_summaries, public.substrate_execution_trajectory_projection, public.substrate_field_state, public.substrate_transport_bus_projection, public.vision_events, public.vision_individual, public.vision_individual_sighting, public.vision_individuals_cursor, public.vision_motion_story, public.vision_motion_story_verdict, public.vision_name_correction, public.vision_office_session, public.vision_percept_expectation, public.vision_person_attribution, public.vision_rollup, public.vision_scene_inventory, public.vision_unresolved, public.vision_visit_belief FROM orion_cortex_exec;
--   REVOKE USAGE ON SCHEMA orion_scope, public FROM orion_cortex_exec;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_cortex_exec;
--   DROP ROLE orion_cortex_exec;
