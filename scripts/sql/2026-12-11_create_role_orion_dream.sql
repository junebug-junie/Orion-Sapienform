-- D1 swing 3: orion-dream logs in as orion_dream.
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
--   cat scripts/sql/2026-12-11_create_role_orion_dream.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-dream/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^DREAM_PG_DSN=postgresql://orion_dream:([^@]+)@.*|\1|p' services/orion-dream/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_dream.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into DREAM_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_dream') THEN
      RAISE EXCEPTION 'refused: role orion_dream does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_dream are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_dream') THEN
      EXECUTE format('ALTER ROLE orion_dream WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_dream WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_dream failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_dream;
GRANT USAGE ON SCHEMA public TO orion_dream;

GRANT SELECT ON public.chat_history_log TO orion_dream;
GRANT SELECT, INSERT, UPDATE ON public.curiosity_compaction TO orion_dream;
GRANT SELECT, INSERT ON public.dream_cycle TO orion_dream;
GRANT SELECT, INSERT ON public.dream_hypothesis TO orion_dream;
GRANT SELECT, INSERT, DELETE ON public.dream_pressure_observation TO orion_dream;
GRANT SELECT, INSERT ON public.dream_replay_item TO orion_dream;
GRANT SELECT ON public.dreams TO orion_dream;
GRANT SELECT ON public.durable_admission_runs TO orion_dream;
GRANT SELECT ON public.journal_entries TO orion_dream;
GRANT SELECT ON public.memory_crystallization_history TO orion_dream;
GRANT SELECT ON public.memory_crystallizations TO orion_dream;
GRANT SELECT ON public.orion_metacog TO orion_dream;
GRANT SELECT ON public.orion_project TO orion_dream;
GRANT SELECT ON public.orion_project_step TO orion_dream;
GRANT SELECT ON public.orion_want_event TO orion_dream;
GRANT SELECT ON public.retro_play_sessions TO orion_dream;
GRANT SELECT ON public.reverie_question TO orion_dream;
GRANT SELECT ON public.reverie_visual_chain TO orion_dream;
GRANT SELECT ON public.temporal_self_arc TO orion_dream;
GRANT SELECT ON public.vision_percept_expectation TO orion_dream;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.chat_history_log, public.curiosity_compaction, public.dream_cycle, public.dream_hypothesis, public.dream_pressure_observation, public.dream_replay_item, public.dreams, public.durable_admission_runs, public.journal_entries, public.memory_crystallization_history, public.memory_crystallizations, public.orion_metacog, public.orion_project, public.orion_project_step, public.orion_want_event, public.retro_play_sessions, public.reverie_question, public.reverie_visual_chain, public.temporal_self_arc, public.vision_percept_expectation FROM orion_dream;
--   REVOKE USAGE ON SCHEMA public FROM orion_dream;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_dream;
--   DROP ROLE orion_dream;
