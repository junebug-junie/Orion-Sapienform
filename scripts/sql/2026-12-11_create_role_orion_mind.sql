-- D1 swing 3: orion-mind logs in as orion_mind.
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
--   cat scripts/sql/2026-12-11_create_role_orion_mind.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-mind/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^MIND_PG_DSN=postgresql://orion_mind:([^@]+)@.*|\1|p' services/orion-mind/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_mind.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into MIND_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_mind') THEN
      RAISE EXCEPTION 'refused: role orion_mind does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_mind are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_mind') THEN
      EXECUTE format('ALTER ROLE orion_mind WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_mind WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_mind failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_mind;
GRANT USAGE ON SCHEMA public TO orion_mind;

GRANT SELECT ON public.act_downstream_use TO orion_mind;
GRANT SELECT ON public.chat_history_log TO orion_mind;
GRANT SELECT ON public.chat_turn_path TO orion_mind;
GRANT SELECT ON public.curiosity_focus_request TO orion_mind;
GRANT SELECT ON public.curiosity_offer_plans TO orion_mind;
GRANT SELECT ON public.curiosity_run_outcomes TO orion_mind;
GRANT SELECT ON public.episode_memory TO orion_mind;
GRANT SELECT ON public.episode_memory_referent TO orion_mind;
GRANT SELECT ON public.experience_use TO orion_mind;
GRANT SELECT ON public.exploration_work TO orion_mind;
GRANT SELECT ON public.field_goal_episode TO orion_mind;
GRANT SELECT ON public.grammar_acts TO orion_mind;
GRANT SELECT ON public.harness_turn_trace TO orion_mind;
GRANT SELECT ON public.journal_entries TO orion_mind;
GRANT SELECT ON public.memory_cards TO orion_mind;
GRANT SELECT, INSERT, UPDATE ON public.orion_project TO orion_mind;
GRANT SELECT ON public.orion_project_choice TO orion_mind;
GRANT SELECT ON public.orion_project_idea TO orion_mind;
GRANT SELECT ON public.orion_project_session TO orion_mind;
GRANT SELECT, INSERT ON public.orion_project_step TO orion_mind;
GRANT SELECT ON public.substrate_attention_self_model TO orion_mind;
GRANT SELECT ON public.temporal_self_event TO orion_mind;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.act_downstream_use, public.chat_history_log, public.chat_turn_path, public.curiosity_focus_request, public.curiosity_offer_plans, public.curiosity_run_outcomes, public.episode_memory, public.episode_memory_referent, public.experience_use, public.exploration_work, public.field_goal_episode, public.grammar_acts, public.harness_turn_trace, public.journal_entries, public.memory_cards, public.orion_project, public.orion_project_choice, public.orion_project_idea, public.orion_project_session, public.orion_project_step, public.substrate_attention_self_model, public.temporal_self_event FROM orion_mind;
--   REVOKE USAGE ON SCHEMA public FROM orion_mind;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_mind;
--   DROP ROLE orion_mind;
