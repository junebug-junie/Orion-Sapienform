-- D1 patch 2 pilot: orion-exo-exploration's own Postgres role (issue #4360 arc, spec
-- docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md).
--
-- Why: the service logged in as the superuser. This role may only read and write its own four
-- exo_exploration_* tables, with exactly the privileges in config/integration/postgres_table_writers.yaml
-- (tests/test_d1_exo_role_sql.py keeps this file and the registry equal). No CREATE on schema public:
-- the service's boot DDL skips tables and indexes that already exist (issue #4795).
-- No sequences: every table keys on a UUID or a text id (checked live read-only 2026-12-09: no
-- sequence depends on an exo_exploration_* table).
--
-- Idempotent: creates the role, or resets its password if it exists; GRANT repeats are no-ops.
-- Hand-applied (CREATE ROLE is not on the post-pull auto-apply allowlist). The password comes from the
-- psql variable pw, never from this file. Apply (one line, from the primary checkout root; reads the
-- password from the DSN in the gitignored services/orion-exo-exploration/.env and sends it on psql's
-- input, not on a command line, so ps cannot show it):
--   { printf '\\set pw %s\n' "$(sed -nE 's|^EXO_EXPLORATION_PG_DSN=postgresql://orion_exo_exploration:([^@]+)@.*|\1|p' services/orion-exo-exploration/.env)"; cat scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql; } | docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1
--
-- This is the ONLY supported apply path. The durable home of the password is that gitignored .env (written
-- 2026-12-09; nowhere else). Re-running the file resets the role's password to whatever the .env holds, which
-- is the intended idempotent behavior: to rotate, change the .env DSN first, re-apply, then redeploy. If the
-- .env still holds another user's DSN, the sed prints nothing and the file refuses (empty password).
-- Applied live 2026-12-09 09:44Z with Juniper's OK (grants verified with has_table_privilege).
--
-- The password: hex only, at least 24 characters (python3 -c 'import secrets;print(secrets.token_hex(24))').
-- Hex needs no URL encoding, so the DSN and the role hold the same text.
--
-- Lost password: no data is lost. The superuser re-runs this file with a freshly generated password (the
-- ALTER ROLE path): write the new DSN into the .env first, re-apply with the command above, then redeploy.
--
-- Server log: live log_statement = none and log_min_duration_statement = -1 (read 2026-12-09 09:19Z), so the
-- set_config line that carries the password is not logged today. Nothing in this file guards that: if someone
-- turns on log_statement = all, a re-apply writes the password into the server log. Check those two settings
-- before re-applying. A failed CREATE/ALTER ROLE does not echo its statement: the DO block re-raises with the
-- SQLSTATE only.

\set ON_ERROR_STOP on
\if :{?pw}
\else
  DO $$ BEGIN RAISE EXCEPTION 'refused: pass the password with -v pw=...'; END $$;
\endif

BEGIN;

-- "IS NOT NULL" so psql prints t, not the password.
SELECT set_config('orion_d1.pw', :'pw', true) IS NOT NULL AS pw_received;

DO $$
DECLARE
  pw text := current_setting('orion_d1.pw');
BEGIN
  IF pw IS NULL OR length(pw) < 24 THEN
    RAISE EXCEPTION 'refused: the password is empty or shorter than 24 characters';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_exo_exploration') THEN
      EXECUTE format('ALTER ROLE orion_exo_exploration WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_exo_exploration WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    -- Re-raise without the statement text, which holds the password.
    RAISE EXCEPTION 'create/alter role orion_exo_exploration failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_exo_exploration;
GRANT USAGE ON SCHEMA public TO orion_exo_exploration;

GRANT SELECT, INSERT, UPDATE ON public.exo_exploration_crawl_runs TO orion_exo_exploration;
GRANT SELECT, INSERT ON public.exo_exploration_interest_rules TO orion_exo_exploration;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.exo_exploration_listings_current TO orion_exo_exploration;
GRANT SELECT, INSERT, DELETE ON public.exo_exploration_listings_observed TO orion_exo_exploration;

COMMIT;

-- Undo (after moving the service back to another DSN):
--   REVOKE ALL ON public.exo_exploration_crawl_runs, public.exo_exploration_interest_rules,
--     public.exo_exploration_listings_current, public.exo_exploration_listings_observed FROM orion_exo_exploration;
--   REVOKE USAGE ON SCHEMA public FROM orion_exo_exploration;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_exo_exploration;
--   DROP ROLE orion_exo_exploration;
-- Verify (expect t, t, f, f):
--   SELECT has_table_privilege('orion_exo_exploration', 'public.exo_exploration_crawl_runs', 'INSERT'),
--          has_table_privilege('orion_exo_exploration', 'public.exo_exploration_listings_current', 'DELETE'),
--          has_table_privilege('orion_exo_exploration', 'public.orion_docker_call', 'SELECT'),
--          has_schema_privilege('orion_exo_exploration', 'public', 'CREATE');
