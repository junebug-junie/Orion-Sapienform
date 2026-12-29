-- D1 swing 3: orion-recall logs in as orion_recall.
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
--   cat scripts/sql/2026-12-11_create_role_orion_recall.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-recall/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^RECALL_SERVICE_PG_DSN=postgresql://orion_recall:([^@]+)@.*|\1|p' services/orion-recall/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_recall.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into RECALL_SERVICE_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_recall') THEN
      RAISE EXCEPTION 'refused: role orion_recall does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_recall are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_recall') THEN
      EXECUTE format('ALTER ROLE orion_recall WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_recall WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_recall failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_recall;
GRANT USAGE ON SCHEMA public TO orion_recall;

GRANT SELECT ON public.aitown_chat_history_log TO orion_recall;
GRANT SELECT ON public.chat_history_log TO orion_recall;
GRANT SELECT ON public.chat_thread TO orion_recall;
GRANT SELECT ON public.chat_thread_move TO orion_recall;
GRANT SELECT ON public.chat_thread_telling TO orion_recall;
GRANT SELECT ON public.collapse_enrichment TO orion_recall;
GRANT SELECT ON public.collapse_mirror TO orion_recall;
GRANT SELECT ON public.compression_artifacts TO orion_recall;
GRANT SELECT ON public.episode_memory TO orion_recall;
GRANT SELECT ON public.episode_memory_evidence TO orion_recall;
GRANT SELECT ON public.episode_memory_referent TO orion_recall;
GRANT SELECT ON public.memory_card_edges TO orion_recall;
GRANT SELECT ON public.memory_cards TO orion_recall;
GRANT SELECT ON public.memory_crystallization_claims TO orion_recall;
GRANT SELECT ON public.memory_crystallization_links TO orion_recall;
GRANT SELECT ON public.memory_crystallization_sources TO orion_recall;
GRANT SELECT ON public.memory_crystallizations TO orion_recall;
GRANT SELECT ON public.memory_hold_event TO orion_recall;
GRANT SELECT ON public.memory_mark TO orion_recall;
GRANT SELECT ON public.memory_mark_void TO orion_recall;
GRANT SELECT ON public.memory_use_reading TO orion_recall;
GRANT SELECT ON public.person TO orion_recall;
GRANT SELECT ON public.person_fact TO orion_recall;
GRANT SELECT, INSERT ON public.recall_telemetry TO orion_recall;
GRANT SELECT ON public.referent_alias TO orion_recall;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.aitown_chat_history_log, public.chat_history_log, public.chat_thread, public.chat_thread_move, public.chat_thread_telling, public.collapse_enrichment, public.collapse_mirror, public.compression_artifacts, public.episode_memory, public.episode_memory_evidence, public.episode_memory_referent, public.memory_card_edges, public.memory_cards, public.memory_crystallization_claims, public.memory_crystallization_links, public.memory_crystallization_sources, public.memory_crystallizations, public.memory_hold_event, public.memory_mark, public.memory_mark_void, public.memory_use_reading, public.person, public.person_fact, public.recall_telemetry, public.referent_alias FROM orion_recall;
--   REVOKE USAGE ON SCHEMA public FROM orion_recall;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_recall;
--   DROP ROLE orion_recall;
