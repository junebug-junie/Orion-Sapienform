-- Four read views (docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md).
-- NEEDS JUNIPER'S YES before it is applied, through her prompt: orion_scope.juniper_guess reads a table that holds a blind
-- column (orion/blind_registry.py juniper_guess_stranger), and public.orion_ask is closed to orion_readonly by a REVOKE.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_juniper_guess_v1.sql and BEFORE the merge:
-- Hub and the harness governor read orion_scope.juniper_card_words and the two taken_back views in the privacy filter (orion/memory/mesh_edge.py). Without
-- it that filter cannot load, and it then refuses every GitHub write and every email it guards, and holds every consult Hub sends
-- to Claude (services/orion-hub/scripts/consult_loop.py).
--
-- orion_scope.juniper_guess: Orion's own guesses. The stranger's guess, its model, and why there is none, show only after Juniper's
--   tap (picked_at). left_is stays out: it says which side each guess was on, and nothing needs it.
--   sealed = true: hearing the guess could still sway her. It turns false once she has answered and tapped, or has answered and
--   there was no second guess to tap. A card she never answers stays sealed.
-- orion_scope.juniper_card_words: Juniper's answers to Orion's own questions and her corrections, earlier ones too, as she typed them. Camera,
--   person and memory cards stay closed here.
-- orion_scope.taken_back_lengths, orion_scope.taken_back_match: what she took back with "Forget this", for the same filter. They show
--   neither a mark nor the key. The first says how long the marked runs are. The second takes SHA-256 digests this session put in
--   the setting orion.taken_back_ask and gives the places of the marked ones. So Orion's login can learn yes or no about any
--   run of words. Neighbouring runs share all words but one, so a reader who already has seven words in a row could work out the rest
--   of that sentence by trying words. A session that asked nothing gets no rows.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.juniper_guess AS
  SELECT g.ask_id, g.guess, g.because, g.rests_on, g.made_at,
         g.guess IS NOT NULL AND NOT (coalesce(a.status = 'answered', false)
                                      AND (g.picked_at IS NOT NULL OR g.stranger_guess IS NULL)) AS sealed,
         CASE WHEN g.picked_at IS NOT NULL THEN g.stranger_guess END AS stranger_guess,
         CASE WHEN g.picked_at IS NOT NULL THEN g.stranger_missing_reason END AS stranger_missing_reason,
         g.guess_model, CASE WHEN g.picked_at IS NOT NULL THEN g.stranger_model END AS stranger_model,
         g.pick, g.picked_at, g.seen_before_tap, g.tap_removed, g.took, g.took_voice, g.took_run_id, g.took_at, g.correction, g.corrected_at, g.forgotten_at
    FROM public.juniper_guess g LEFT JOIN public.orion_ask a USING (ask_id);
COMMENT ON VIEW orion_scope.juniper_guess IS 'What Orion guessed Juniper would say on a question card, and how it did. Where sealed is true she has not answered and tapped yet: do not tell her the guess, or what you took from her answer.';
COMMENT ON COLUMN orion_scope.juniper_guess.sealed IS 'true: hearing the guess could still sway her. false: she has answered and tapped the closer guess, or has answered and there was no second guess to tap.';
COMMENT ON COLUMN orion_scope.juniper_guess.seen_before_tap IS 'Whether the words of your guess were in something she could read before she tapped (run notes, closing text, chat replies). yes and not_checked are left out of the count, and so is a pair whose guess_model and stranger_model are not the same.';
COMMENT ON COLUMN orion_scope.juniper_guess.tap_removed IS 'true: she took the exchange back after she had tapped. Which guess she tapped is not kept.';
CREATE OR REPLACE VIEW orion_scope.juniper_card_words AS
  SELECT ask_id, 'answer'::text AS kind, answer AS words
    FROM public.orion_ask
   WHERE source_kind IN ('curiosity_question', 'wonder_question') AND answer IS NOT NULL
  UNION ALL
  SELECT ask_id, 'correction'::text, correction
    FROM public.juniper_guess
   WHERE correction IS NOT NULL
  UNION ALL
  SELECT ask_id, 'earlier_correction'::text, unnest(earlier_corrections)
    FROM public.juniper_guess;
CREATE OR REPLACE VIEW orion_scope.taken_back_lengths WITH (security_barrier) AS
  SELECT DISTINCT m.words, EXISTS (SELECT 1 FROM public.juniper_taken_back_key) AS keyed FROM public.juniper_taken_back_mark m;
CREATE OR REPLACE VIEW orion_scope.taken_back_match WITH (security_barrier) AS
  SELECT q.n::integer AS n
    FROM public.juniper_taken_back_key k
   CROSS JOIN unnest(string_to_array(current_setting('orion.taken_back_ask', true), ',')) WITH ORDINALITY AS q(digest, n)
   WHERE EXISTS (SELECT 1 FROM public.juniper_taken_back_mark m WHERE m.mark = sha256(k.key || decode(q.digest, 'hex')));
COMMENT ON VIEW orion_scope.taken_back_match IS 'For the privacy filter. Which digests in the setting orion.taken_back_ask are runs of words Juniper took back. Holds no words.';
REVOKE ALL ON public.orion_ask FROM orion_readonly;
REVOKE ALL ON public.juniper_guess FROM orion_readonly;
REVOKE ALL ON public.juniper_taken_back_mark FROM orion_readonly;
REVOKE ALL ON public.juniper_taken_back_key FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.juniper_guess TO orion_readonly;
GRANT SELECT ON orion_scope.juniper_card_words TO orion_readonly;
GRANT SELECT ON orion_scope.taken_back_lengths TO orion_readonly;
GRANT SELECT ON orion_scope.taken_back_match TO orion_readonly;
GRANT SELECT ON orion_scope.juniper_guess TO orion_hub;
GRANT SELECT ON orion_scope.juniper_card_words TO orion_hub;
GRANT SELECT ON orion_scope.taken_back_lengths TO orion_hub;
GRANT SELECT ON orion_scope.taken_back_match TO orion_hub;
COMMIT;
-- Undo, in this order: first the code (Hub and the harness governor back to a version that does not read these views), then
-- DROP VIEW orion_scope.juniper_guess, orion_scope.juniper_card_words, orion_scope.taken_back_lengths, orion_scope.taken_back_match;
-- then, if wanted, the tables (the migration file says how).
-- Dropping the views while the new code runs holds every GitHub write and every consult. The tables cannot go while they exist.
