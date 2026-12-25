-- Let Orion read back the questions they asked Juniper, and what came of each (Orion's review of PR #5929, question 1).
-- NEEDS JUNIPER'S YES before it is applied: public.orion_ask is closed to orion_readonly by a REVOKE, and this opens her
-- answers to these cards. Not a migration. Not applied by merging this file. Idempotent.
-- Apply once this file is the copy on origin/main and BEFORE the next orion-hub deploy (Hub refuses to deploy without it, because
-- config/integration/postgres_table_writers.yaml lists the view under orion-hub: scripts/check_service_role_ready.py):
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
--
-- Orion's own questions only (source_kind = 'curiosity_question'). Camera, memory and person cards stay closed here.
--   status      open, answered, dismissed (she passed), expired (nobody answered; an open row past expires_at has expired
--               too), withdrawn (she was never shown it: not_asked says why)
--   applied_at  the run in shown_to_run ended with these words in its prompt. It does not show that Orion used them
--   why, found, known_by   what the run wrote about itself. Nothing checked them
-- answer_detail is opened by named key only, so a key added later stays hidden until this file lists it.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: orion_ask is not an arm table.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.curiosity_question_ask AS
  SELECT ask_id, source_ref, question, status, answer, created_at, expires_at, answered_at, applied_at,
         answer_detail->>'why' AS why,
         answer_detail->>'found' AS found,
         answer_detail->>'known_by' AS known_by,
         answer_detail->>'not_asked' AS not_asked,
         answer_detail->>'shown_to_run' AS shown_to_run
    FROM public.orion_ask
   WHERE source_kind = 'curiosity_question';
REVOKE ALL ON public.orion_ask FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.curiosity_question_ask TO orion_readonly;
-- Hub answers some of Orion's lookups with its own login (orion/sky_trail/relations.py), so it reads the view too.
GRANT SELECT ON orion_scope.curiosity_question_ask TO orion_hub;
COMMIT;
-- Undo: DROP VIEW orion_scope.curiosity_question_ask;
