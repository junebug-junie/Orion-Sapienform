-- D1 swing 3: orion-substrate-runtime logs in as orion_substrate_runtime.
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
--   cat scripts/sql/2026-12-11_create_role_orion_substrate_runtime.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-substrate-runtime/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^SUBSTRATE_RUNTIME_PG_DSN=postgresql://orion_substrate_runtime:([^@]+)@.*|\1|p' services/orion-substrate-runtime/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_substrate_runtime.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into SUBSTRATE_RUNTIME_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_substrate_runtime') THEN
      RAISE EXCEPTION 'refused: role orion_substrate_runtime does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_substrate_runtime are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_substrate_runtime') THEN
      EXECUTE format('ALTER ROLE orion_substrate_runtime WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_substrate_runtime WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_substrate_runtime failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_substrate_runtime;
GRANT USAGE ON SCHEMA orion_scope TO orion_substrate_runtime;
GRANT USAGE ON SCHEMA public TO orion_substrate_runtime;

GRANT SELECT ON orion_scope.temporal_self_event TO orion_substrate_runtime;
GRANT SELECT ON public.chat_history_log TO orion_substrate_runtime;
GRANT SELECT ON public.experience_use TO orion_substrate_runtime;
GRANT SELECT ON public.grammar_events TO orion_substrate_runtime;
GRANT SELECT ON public.orion_ask TO orion_substrate_runtime;
GRANT SELECT ON public.orion_biometrics_summary TO orion_substrate_runtime;
GRANT SELECT ON public.person TO orion_substrate_runtime;
GRANT SELECT ON public.person_link TO orion_substrate_runtime;
GRANT SELECT ON public.reading_resonance TO orion_substrate_runtime;
GRANT SELECT ON public.retro_sitting TO orion_substrate_runtime;
GRANT SELECT ON public.retro_watch_look TO orion_substrate_runtime;
GRANT SELECT ON public.retro_watch_preference TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_active_node_pressure_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_attention_broadcast_log TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_attention_broadcast_projection TO orion_substrate_runtime;
GRANT SELECT ON public.substrate_attention_frames TO orion_substrate_runtime;
GRANT SELECT ON public.substrate_attention_schema TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_attention_self_model TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_brain_frame_log TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_chat_session_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_coalition_dwell_log TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_codebase_delta_log TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_codebase_mass_baseline TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_endogenous_curiosity_candidates TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_episode_summaries TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_execution_trajectory_projection TO orion_substrate_runtime;
GRANT SELECT ON public.substrate_field_applied_deltas TO orion_substrate_runtime;
GRANT SELECT, INSERT ON public.substrate_graph_journal TO orion_substrate_runtime;
GRANT SELECT ON public.substrate_hub_presence TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_llm_inference_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_node_biometrics_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_node_prediction_error_history TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_node_signal_history TO orion_substrate_runtime;
GRANT SELECT, INSERT ON public.substrate_organ_emissions TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_perception_embedding_baseline TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_reducer_quarantine TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_reduction_cursor TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_reduction_receipts TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_route_arbitration_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_storage_write_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, DELETE ON public.substrate_system_one_appraisal TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_transport_bus_projection TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_turn_referent TO orion_substrate_runtime;
GRANT SELECT, INSERT, UPDATE ON public.substrate_vision_organ_projection TO orion_substrate_runtime;
GRANT SELECT ON public.vision_individual TO orion_substrate_runtime;
GRANT SELECT ON public.vision_individual_pair_verdict TO orion_substrate_runtime;
GRANT SELECT ON public.vision_rollup TO orion_substrate_runtime;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON orion_scope.temporal_self_event, public.chat_history_log, public.experience_use, public.grammar_events, public.orion_ask, public.orion_biometrics_summary, public.person, public.person_link, public.reading_resonance, public.retro_sitting, public.retro_watch_look, public.retro_watch_preference, public.substrate_active_node_pressure_projection, public.substrate_attention_broadcast_log, public.substrate_attention_broadcast_projection, public.substrate_attention_frames, public.substrate_attention_schema, public.substrate_attention_self_model, public.substrate_brain_frame_log, public.substrate_chat_session_projection, public.substrate_coalition_dwell_log, public.substrate_codebase_delta_log, public.substrate_codebase_mass_baseline, public.substrate_endogenous_curiosity_candidates, public.substrate_episode_summaries, public.substrate_execution_trajectory_projection, public.substrate_field_applied_deltas, public.substrate_graph_journal, public.substrate_hub_presence, public.substrate_llm_inference_projection, public.substrate_node_biometrics_projection, public.substrate_node_prediction_error_history, public.substrate_node_signal_history, public.substrate_organ_emissions, public.substrate_perception_embedding_baseline, public.substrate_reducer_quarantine, public.substrate_reduction_cursor, public.substrate_reduction_receipts, public.substrate_route_arbitration_projection, public.substrate_storage_write_projection, public.substrate_system_one_appraisal, public.substrate_transport_bus_projection, public.substrate_turn_referent, public.substrate_vision_organ_projection, public.vision_individual, public.vision_individual_pair_verdict, public.vision_rollup FROM orion_substrate_runtime;
--   REVOKE USAGE ON SCHEMA orion_scope, public FROM orion_substrate_runtime;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_substrate_runtime;
--   DROP ROLE orion_substrate_runtime;
