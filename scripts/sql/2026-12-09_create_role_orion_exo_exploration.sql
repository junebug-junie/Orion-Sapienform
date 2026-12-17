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
-- Idempotent: GRANT repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password if it exists.
-- Hand-applied (CREATE ROLE is not on the post-pull auto-apply allowlist). The psql variable pw carries a
-- SCRAM-SHA-256 VERIFIER (a salted hash), never the plain password: scripts/pg_scram_verifier.py computes it
-- client-side, the way psql's \password does, so no statement text (server log, pg_stat_activity,
-- pg_stat_statements) ever holds the password itself (PR #4838, Orion round 3). The file refuses a value that
-- is not a verifier. Apply (one line, from the primary checkout root; reads the password from the DSN in the
-- gitignored services/orion-exo-exploration/.env and pipes it, never on a command line, so ps cannot show it):
--   { printf '\\set pw %s\n' "$(sed -nE 's|^EXO_EXPLORATION_PG_DSN=postgresql://orion_exo_exploration:([^@]+)@.*|\1|p' services/orion-exo-exploration/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- These are the only supported apply paths. The durable home of the password is that gitignored .env (written
-- 2026-12-09; nowhere else). Running command 2 again resets the role's password to whatever the .env holds (a new
-- salt, the same password), which is the intended idempotent behavior: to rotate, change the .env DSN first,
-- re-apply, then redeploy. If the .env still holds another user's DSN, the sed prints nothing, the verifier
-- script refuses, and so does this file.
-- Applied live 2026-12-09 09:44Z with Juniper's OK (grants verified with has_table_privilege). That first apply
-- used the older plain-password form; live log_statement was none, so nothing logged it.
--
-- The password: hex only, at least 24 characters (python3 -c 'import secrets;print(secrets.token_hex(24))').
-- Hex needs no URL encoding, so the DSN and the role hold the same text.
--
-- Lost password: no data is lost. The superuser re-runs this file with a freshly generated password (the
-- ALTER ROLE path): write the new DSN into the .env first, re-apply with the command above, then redeploy.
--
-- Who can see statement text: orion_readonly sees '<insufficient privilege>' in pg_stat_activity.query and
-- pg_stat_statements.query for every other role's session (it is not a member of pg_read_all_stats; checked live
-- 2026-12-09). Superusers and the server log can see statement text, so only the verifier ever goes there.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_exo_exploration') THEN
      RAISE EXCEPTION 'refused: role orion_exo_exploration does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_exo_exploration are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_exo_exploration') THEN
      EXECUTE format('ALTER ROLE orion_exo_exploration WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_exo_exploration WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    -- Re-raise without the statement text.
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