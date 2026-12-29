-- Two read views (docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md).
-- NEEDS JUNIPER'S YES before it is applied, through her prompt: orion_scope.juniper_guess reads a table that holds a blind
-- column (orion/blind_registry.py juniper_guess_stranger), and public.orion_ask is closed to orion_readonly by a REVOKE.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_juniper_guess_v1.sql and BEFORE the merge:
-- Hub and the harness governor read orion_scope.juniper_card_words in the privacy filter (orion/memory/mesh_edge.py). Without
-- it that filter cannot load, and it then refuses every GitHub write and every email it guards.
--
-- orion_scope.juniper_guess: Orion's own guesses. The stranger's guess, and why there is none, show only after Juniper's
--   tap (picked_at). left_is stays out: it says which side each guess was on, and nothing needs it.
-- orion_scope.juniper_card_words: Juniper's answers to Orion's own questions and her corrections, as she typed them. Camera,
--   person and memory cards stay closed here.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.juniper_guess AS
  SELECT ask_id, guess, because, rests_on, made_at,
         CASE WHEN picked_at IS NOT NULL THEN stranger_guess END AS stranger_guess,
         CASE WHEN picked_at IS NOT NULL THEN stranger_missing_reason END AS stranger_missing_reason,
         pick, picked_at, took, took_voice, took_run_id, took_at, correction, corrected_at, forgotten_at
    FROM public.juniper_guess;
CREATE OR REPLACE VIEW orion_scope.juniper_card_words AS
  SELECT ask_id, 'answer'::text AS kind, answer AS words
    FROM public.orion_ask
   WHERE source_kind IN ('curiosity_question', 'wonder_question') AND answer IS NOT NULL
  UNION ALL
  SELECT ask_id, 'correction'::text, correction
    FROM public.juniper_guess
   WHERE correction IS NOT NULL;
REVOKE ALL ON public.orion_ask FROM orion_readonly;
REVOKE ALL ON public.juniper_guess FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.juniper_guess TO orion_readonly;
GRANT SELECT ON orion_scope.juniper_card_words TO orion_readonly;
GRANT SELECT ON orion_scope.juniper_guess TO orion_hub;
GRANT SELECT ON orion_scope.juniper_card_words TO orion_hub;
COMMIT;
-- Undo: DROP VIEW orion_scope.juniper_guess, orion_scope.juniper_card_words;
