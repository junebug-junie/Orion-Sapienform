-- D1 swing 3: orion-field-digester logs in as orion_field_digester.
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
--   cat scripts/sql/2026-12-11_create_role_orion_field_digester.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-field-digester/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^FIELD_DIGESTER_PG_DSN=postgresql://orion_field_digester:([^@]+)@.*|\1|p' services/orion-field-digester/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_field_digester.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into FIELD_DIGESTER_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_field_digester') THEN
      RAISE EXCEPTION 'refused: role orion_field_digester does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_field_digester are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_field_digester') THEN
      EXECUTE format('ALTER ROLE orion_field_digester WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_field_digester WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_field_digester failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_field_digester;
GRANT USAGE ON SCHEMA public TO orion_field_digester;

GRANT SELECT ON public.attention_salience_trace TO orion_field_digester;
GRANT SELECT ON public.bus_tract TO orion_field_digester;
GRANT SELECT ON public.bus_traffic_rollup_5m TO orion_field_digester;
GRANT SELECT ON public.chat_message TO orion_field_digester;
GRANT SELECT ON public.cockpit_turn_sighting TO orion_field_digester;
GRANT SELECT ON public.curiosity_run_outcomes TO orion_field_digester;
GRANT SELECT ON public.experience_shown TO orion_field_digester;
GRANT SELECT ON public.experience_use TO orion_field_digester;
GRANT SELECT ON public.gpu_pool_events TO orion_field_digester;
GRANT SELECT ON public.gpu_pool_leases TO orion_field_digester;
GRANT SELECT ON public.grammar_acts TO orion_field_digester;
GRANT SELECT ON public.home_cooling_sample TO orion_field_digester;
GRANT SELECT ON public.hub_attention_minute TO orion_field_digester;
GRANT SELECT ON public.llm_call_usage TO orion_field_digester;
GRANT SELECT ON public.mind_atlas_concept TO orion_field_digester;
GRANT SELECT ON public.mind_atlas_contact TO orion_field_digester;
GRANT SELECT ON public.mind_atlas_window TO orion_field_digester;
GRANT SELECT ON public.mind_runs TO orion_field_digester;
GRANT SELECT ON public.notify_requests TO orion_field_digester;
GRANT SELECT ON public.orion_biometrics_summary TO orion_field_digester;
GRANT SELECT ON public.reading_durable_turn TO orion_field_digester;
GRANT SELECT ON public.substrate_durable_run_state TO orion_field_digester;
GRANT SELECT, INSERT, DELETE ON public.substrate_field_applied_deltas TO orion_field_digester;
GRANT SELECT, INSERT, UPDATE ON public.substrate_field_digest_cursor TO orion_field_digester;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.substrate_field_state TO orion_field_digester;
GRANT SELECT ON public.substrate_reduction_receipts TO orion_field_digester;
GRANT SELECT ON public.substrate_runtime_control_surface TO orion_field_digester;
GRANT SELECT ON public.temporal_self_event TO orion_field_digester;
GRANT SELECT ON public.vision_events TO orion_field_digester;
GRANT SELECT ON public.whole_body_structure_hourly TO orion_field_digester;
GRANT SELECT ON public.world_pulse_read_seed TO orion_field_digester;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.attention_salience_trace, public.bus_tract, public.bus_traffic_rollup_5m, public.chat_message, public.cockpit_turn_sighting, public.curiosity_run_outcomes, public.experience_shown, public.experience_use, public.gpu_pool_events, public.gpu_pool_leases, public.grammar_acts, public.home_cooling_sample, public.hub_attention_minute, public.llm_call_usage, public.mind_atlas_concept, public.mind_atlas_contact, public.mind_atlas_window, public.mind_runs, public.notify_requests, public.orion_biometrics_summary, public.reading_durable_turn, public.substrate_durable_run_state, public.substrate_field_applied_deltas, public.substrate_field_digest_cursor, public.substrate_field_state, public.substrate_reduction_receipts, public.substrate_runtime_control_surface, public.temporal_self_event, public.vision_events, public.whole_body_structure_hourly, public.world_pulse_read_seed FROM orion_field_digester;
--   REVOKE USAGE ON SCHEMA public FROM orion_field_digester;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_field_digester;
--   DROP ROLE orion_field_digester;
