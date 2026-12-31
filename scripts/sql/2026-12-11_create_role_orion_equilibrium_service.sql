-- D1 swing 2: orion-equilibrium-service logs in as orion_equilibrium_service, and can only read.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service .env_example used to hold a Postgres superuser URL.
-- This role gets SELECT on the reads in config/integration/postgres_table_writers.yaml.
-- No INSERT, UPDATE, DELETE, or CREATE. It is not a member of orion_readonly.
-- tests/test_d1_swing2_role_sql.py keeps this file equal to the registry.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_equilibrium_service.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-equilibrium-service/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^EQUILIBRIUM_SERVICE_PG_DSN=postgresql://orion_equilibrium_service:([^@]+)@.*|\1|p' services/orion-equilibrium-service/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_equilibrium_service.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into EQUILIBRIUM_SERVICE_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_equilibrium_service') THEN
      RAISE EXCEPTION 'refused: role orion_equilibrium_service does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_equilibrium_service are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_equilibrium_service') THEN
      EXECUTE format('ALTER ROLE orion_equilibrium_service WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_equilibrium_service WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_equilibrium_service failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_equilibrium_service;
GRANT USAGE ON SCHEMA public TO orion_equilibrium_service;

GRANT SELECT ON public.harness_turn_trace TO orion_equilibrium_service;
GRANT SELECT ON public.self_signal_hour TO orion_equilibrium_service;
GRANT SELECT ON public.self_signal_outcome_association TO orion_equilibrium_service;
GRANT SELECT ON public.substrate_attention_self_model TO orion_equilibrium_service;
GRANT SELECT ON public.substrate_node_prediction_error_history TO orion_equilibrium_service;
GRANT SELECT ON public.substrate_node_signal_history TO orion_equilibrium_service;
GRANT SELECT ON public.transport_baseline_hourly TO orion_equilibrium_service;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.harness_turn_trace, public.self_signal_hour, public.self_signal_outcome_association, public.substrate_attention_self_model, public.substrate_node_prediction_error_history, public.substrate_node_signal_history, public.transport_baseline_hourly FROM orion_equilibrium_service;
--   REVOKE USAGE ON SCHEMA public FROM orion_equilibrium_service;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_equilibrium_service;
--   DROP ROLE orion_equilibrium_service;
