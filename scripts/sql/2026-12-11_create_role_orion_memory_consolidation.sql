-- D1 swing 1: orion-memory-consolidation logs in as orion_memory_consolidation.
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
--   cat scripts/sql/2026-12-11_create_role_orion_memory_consolidation.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-memory-consolidation/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^MEMORY_CONSOLIDATION_PG_DSN=postgresql://orion_memory_consolidation:([^@]+)@.*|\1|p' services/orion-memory-consolidation/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_memory_consolidation.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into MEMORY_CONSOLIDATION_PG_DSN in that .env first. Do not commit it. Do not print it.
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
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_memory_consolidation') THEN
      RAISE EXCEPTION 'refused: role orion_memory_consolidation does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_memory_consolidation are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_memory_consolidation') THEN
      EXECUTE format('ALTER ROLE orion_memory_consolidation WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_memory_consolidation WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_memory_consolidation failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_memory_consolidation;
GRANT USAGE ON SCHEMA public TO orion_memory_consolidation;

GRANT SELECT ON public.attention_loop_outcome TO orion_memory_consolidation;
GRANT SELECT ON public.chat_history_log TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.chat_thread TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.chat_thread_keep TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.chat_thread_move TO orion_memory_consolidation;
GRANT SELECT ON public.chat_thread_telling TO orion_memory_consolidation;
GRANT SELECT ON public.chat_turn_path TO orion_memory_consolidation;
GRANT SELECT ON public.episode_distill_run TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.episode_memory TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.episode_memory_event TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.episode_memory_evidence TO orion_memory_consolidation;
GRANT SELECT ON public.episode_memory_referent TO orion_memory_consolidation;
GRANT SELECT ON public.grammar_events TO orion_memory_consolidation;
GRANT INSERT ON public.memory_card_history TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.memory_cards TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.memory_concept_relation_decisions TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.memory_consolidation_windows TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.memory_crystallization_claims TO orion_memory_consolidation;
GRANT INSERT ON public.memory_crystallization_history TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.memory_crystallization_links TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.memory_crystallization_sources TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.memory_crystallizations TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.memory_episode_shadow TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.memory_graph_suggest_drafts TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.memory_tension_shadow TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE ON public.orion_ask TO orion_memory_consolidation;
GRANT SELECT ON public.referent_alias TO orion_memory_consolidation;
GRANT SELECT, INSERT, UPDATE, TRUNCATE ON public.referent_projection TO orion_memory_consolidation;
GRANT SELECT, INSERT ON public.substrate_graph_journal TO orion_memory_consolidation;
GRANT USAGE, SELECT ON SEQUENCE public.chat_thread_move_seq_seq TO orion_memory_consolidation;
COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON public.attention_loop_outcome, public.chat_history_log, public.chat_thread, public.chat_thread_keep, public.chat_thread_move, public.chat_thread_telling, public.chat_turn_path, public.episode_distill_run, public.episode_memory, public.episode_memory_event, public.episode_memory_evidence, public.episode_memory_referent, public.grammar_events, public.memory_card_history, public.memory_cards, public.memory_concept_relation_decisions, public.memory_consolidation_windows, public.memory_crystallization_claims, public.memory_crystallization_history, public.memory_crystallization_links, public.memory_crystallization_sources, public.memory_crystallizations, public.memory_episode_shadow, public.memory_graph_suggest_drafts, public.memory_tension_shadow, public.orion_ask, public.referent_alias, public.referent_projection, public.substrate_graph_journal FROM orion_memory_consolidation;
--   REVOKE ALL ON SEQUENCE public.chat_thread_move_seq_seq FROM orion_memory_consolidation;
--   REVOKE USAGE ON SCHEMA public FROM orion_memory_consolidation;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_memory_consolidation;
--   DROP ROLE orion_memory_consolidation;
