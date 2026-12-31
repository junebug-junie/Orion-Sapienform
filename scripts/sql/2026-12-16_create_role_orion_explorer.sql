-- orion-explorer's own Postgres role (issue #5157, task C6).
-- WAITS FOR JUNIPER'S YES. Not a migration: CREATE ROLE is never applied by itself after a pull.
--
-- The role writes its own four tables, and may add one row to experience_blind_window: when the comparison of modes closes, stored at
-- the first context-led look. It can not change or remove a row there. It writes nothing else. It reads the rest of the mesh as orion_readonly, which it must ask for with
-- SET LOCAL ROLE (NOINHERIT), so it sees what Orion sees and no blind column. It has no right
-- of its own on scout_look: it reads the sentinels' looks as orion_readonly too, through orion_scope.scout_look, which hides
-- picked_by and reach while the modes are compared.
-- No DELETE: the ledger is not erased. No CREATE on schema public: the service makes no table at boot.
-- tests/test_orion_explorer_role_sql.py keeps this file and config/integration/postgres_table_writers.yaml equal.
--
-- Apply after manual_migration_exploration_v1.sql. Idempotent. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-16_create_role_orion_explorer.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The password goes in as a SCRAM verifier, never as text (see 2026-12-09_create_role_orion_exo_exploration.sql).
-- Its only home is EXPLORER_PG_DSN in the gitignored services/orion-explorer/.env: 48 hex characters,
-- python3 -c 'import secrets;print(secrets.token_hex(24))'. One line, from the primary checkout root:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^EXPLORER_PG_DSN=postgresql://orion_explorer:([^@]+)@.*|\1|p' services/orion-explorer/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-16_create_role_orion_explorer.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
-- Then: python3 scripts/check_orion_explorer_writes_live.py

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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_explorer') THEN
      RAISE EXCEPTION 'refused: role orion_explorer does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_explorer are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_explorer') THEN
      EXECUTE format('ALTER ROLE orion_explorer WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_explorer WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    -- Re-raise without the statement text.
    RAISE EXCEPTION 'create/alter role orion_explorer failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_explorer;
GRANT USAGE ON SCHEMA public TO orion_explorer;

GRANT orion_readonly TO orion_explorer;

GRANT SELECT, INSERT ON public.experience_blind_window TO orion_explorer;
GRANT SELECT, INSERT ON public.exploration_finding TO orion_explorer;
GRANT SELECT, INSERT, UPDATE ON public.exploration_work TO orion_explorer;
GRANT SELECT, INSERT, UPDATE ON public.link_candidate TO orion_explorer;
GRANT SELECT, INSERT, UPDATE ON public.work_chain TO orion_explorer;

COMMIT;

-- Undo (after the service is stopped):
--   REVOKE ALL ON public.experience_blind_window, public.exploration_finding, public.exploration_work, public.link_candidate, public.work_chain
--     FROM orion_explorer;
--   REVOKE orion_readonly FROM orion_explorer;
--   REVOKE USAGE ON SCHEMA public FROM orion_explorer;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_explorer;
--   DROP ROLE orion_explorer;
