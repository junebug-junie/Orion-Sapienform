-- D1 swing 1: orion-body-roam logs in as orion_body_roam.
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
--   cat scripts/sql/2026-12-11_create_role_orion_body_roam.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-body-roam/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^BODY_ROAM_PG_DSN=postgresql://orion_body_roam:([^@]+)@.*|\1|p' services/orion-body-roam/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_body_roam.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into BODY_ROAM_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_body_roam') THEN
      RAISE EXCEPTION 'refused: role orion_body_roam does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_body_roam are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_body_roam') THEN
      EXECUTE format('ALTER ROLE orion_body_roam WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_body_roam WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_body_roam failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_body_roam;
GRANT USAGE ON SCHEMA public TO orion_body_roam;

GRANT SELECT, INSERT, UPDATE, DELETE ON public.body_place TO orion_body_roam;
GRANT SELECT, INSERT ON public.body_place_forgotten TO orion_body_roam;
GRANT SELECT, INSERT, DELETE ON public.body_place_refused TO orion_body_roam;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.body_place_route TO orion_body_roam;
GRANT SELECT ON public.body_roam_decision TO orion_body_roam;
REVOKE UPDATE ON public.body_roam_decision FROM orion_body_roam;
GRANT UPDATE ("look_embedding", "look_sha256", "caption", "place_id", "place_is_new", "belief", "place_sure", "route_guess", "options") ON public.body_roam_decision TO orion_body_roam;
GRANT INSERT ON public.body_roam_motion_model TO orion_body_roam;
GRANT SELECT ON public.embodied_roam_segment TO orion_body_roam;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.body_place, public.body_place_forgotten, public.body_place_refused, public.body_place_route, public.body_roam_decision, public.body_roam_motion_model, public.embodied_roam_segment FROM orion_body_roam;
--   REVOKE USAGE ON SCHEMA public FROM orion_body_roam;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_body_roam;
--   DROP ROLE orion_body_roam;
