-- D1 swing 4: orion-topic-foundry logs in as orion_topic_foundry.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service .env_example used to hold a Postgres superuser URL.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing4_role_sql.py keeps this file equal to the registry.
-- Hand-applied. This file does not create the role by itself.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_topic_foundry.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-topic-foundry/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^TOPIC_FOUNDRY_SERVICE_PG_DSN=postgresql://orion_topic_foundry:([^@]+)@.*|\1|p' services/orion-topic-foundry/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_topic_foundry.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into TOPIC_FOUNDRY_SERVICE_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_topic_foundry') THEN
      RAISE EXCEPTION 'refused: role orion_topic_foundry does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_topic_foundry are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_topic_foundry') THEN
      EXECUTE format('ALTER ROLE orion_topic_foundry WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_topic_foundry WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_topic_foundry failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_topic_foundry;
GRANT USAGE ON SCHEMA public TO orion_topic_foundry;

GRANT SELECT ON public.aitown_chat_history_log TO orion_topic_foundry;
GRANT SELECT ON public.chat_history_log TO orion_topic_foundry;
GRANT SELECT ON public.self_knowledge_items TO orion_topic_foundry;
GRANT SELECT, INSERT ON public.topic_foundry_boundary_cache TO orion_topic_foundry;
GRANT SELECT, INSERT, DELETE ON public.topic_foundry_conversation_blocks TO orion_topic_foundry;
GRANT SELECT, INSERT ON public.topic_foundry_conversation_overrides TO orion_topic_foundry;
GRANT SELECT, INSERT, DELETE ON public.topic_foundry_conversations TO orion_topic_foundry;
GRANT SELECT, INSERT ON public.topic_foundry_datasets TO orion_topic_foundry;
GRANT SELECT, INSERT ON public.topic_foundry_drift TO orion_topic_foundry;
GRANT SELECT, INSERT, DELETE ON public.topic_foundry_edges TO orion_topic_foundry;
GRANT SELECT, INSERT, UPDATE ON public.topic_foundry_enrichment_cache TO orion_topic_foundry;
GRANT SELECT, INSERT ON public.topic_foundry_events TO orion_topic_foundry;
GRANT SELECT, INSERT ON public.topic_foundry_model_events TO orion_topic_foundry;
GRANT SELECT, INSERT, UPDATE ON public.topic_foundry_models TO orion_topic_foundry;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.topic_foundry_runs TO orion_topic_foundry;
GRANT SELECT, INSERT, UPDATE ON public.topic_foundry_segments TO orion_topic_foundry;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.aitown_chat_history_log, public.chat_history_log, public.self_knowledge_items, public.topic_foundry_boundary_cache, public.topic_foundry_conversation_blocks, public.topic_foundry_conversation_overrides, public.topic_foundry_conversations, public.topic_foundry_datasets, public.topic_foundry_drift, public.topic_foundry_edges, public.topic_foundry_enrichment_cache, public.topic_foundry_events, public.topic_foundry_model_events, public.topic_foundry_models, public.topic_foundry_runs, public.topic_foundry_segments FROM orion_topic_foundry;
--   REVOKE USAGE ON SCHEMA public FROM orion_topic_foundry;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_topic_foundry;
--   DROP ROLE orion_topic_foundry;
