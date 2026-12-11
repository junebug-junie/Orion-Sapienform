-- D1 swing 1: orion-hardware-watch logs in as orion_hardware_watch.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service's compose file used to copy the root superuser URL into POSTGRES_URI.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing1_role_sql.py keeps this file equal to the registry.
--
-- Idempotent: creates the role, or resets its password if it exists. GRANT repeats are no-ops.
-- Hand-applied. CREATE ROLE is not a post-pull migration. Not applied yet: wait for Juniper.
-- The psql variable pw is a SCRAM-SHA-256 verifier from scripts/pg_scram_verifier.py, never
-- the plain password. Apply from the primary checkout root. The password is read from the
-- gitignored services/orion-hardware-watch/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^HARDWARE_WATCH_PG_DSN=postgresql://orion_hardware_watch:([^@]+)@.*|\1|p' services/orion-hardware-watch/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_hardware_watch.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into HARDWARE_WATCH_PG_DSN in that .env first. Do not commit it. Do not print it.
--
-- Lost password: no data is lost. Write a new DSN into the .env, re-run the command
-- (the ALTER ROLE path), then redeploy.
--
-- A failed CREATE/ALTER ROLE re-raises with the SQLSTATE only.

\set ON_ERROR_STOP on
\if :{?pw}
\else
  DO $$ BEGIN RAISE EXCEPTION 'refused: pass the SCRAM verifier with \set pw (see the header)'; END $$;
\endif

BEGIN;

-- "IS NOT NULL" so psql prints t, not the verifier.
SELECT set_config('orion_d1.pw', :'pw', true) IS NOT NULL AS pw_received;

DO $$
DECLARE
  pw text := current_setting('orion_d1.pw');
BEGIN
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_hardware_watch') THEN
      EXECUTE format('ALTER ROLE orion_hardware_watch WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_hardware_watch WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_hardware_watch failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_hardware_watch;
GRANT USAGE ON SCHEMA public TO orion_hardware_watch;

GRANT SELECT, INSERT, UPDATE ON public.hardware_watch_incident TO orion_hardware_watch;
GRANT SELECT ON public.home_cooling_sample TO orion_hardware_watch;
GRANT SELECT ON public.orion_biometrics_summary TO orion_hardware_watch;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.hardware_watch_incident, public.home_cooling_sample, public.orion_biometrics_summary FROM orion_hardware_watch;
--   REVOKE USAGE ON SCHEMA public FROM orion_hardware_watch;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_hardware_watch;
--   DROP ROLE orion_hardware_watch;
