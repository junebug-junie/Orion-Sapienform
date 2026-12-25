-- Let Orion, and the daily trial check, read the new columns of their "Who am I now?" sittings (spec
-- docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 11): their own words, choices and marks.
-- Named columns only, like the grant of 2026-12-22, so any column added later stays closed until reviewed.
-- self_concept_history needs no grant: orion_readonly already reads the whole table.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_self_now_story_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_self_now_story.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column: Orion's own text and marks, ids of records they were shown, times, a reason a run could
-- not start.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    story_text, story_refs, written_text, changed_text, answer_text, prior_entry_id, choice, rests_on, disagreements, decision,
    replies, draft_state, reread_due_at, reread_run_id, reread_sent_at, reread_tries, reread_last_reason, reread_answer, reread_at
) ON public.self_now_sitting TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT (story_text, story_refs, written_text, changed_text, answer_text, prior_entry_id, choice, rests_on, disagreements,
--   decision, replies, draft_state, reread_due_at, reread_run_id, reread_sent_at, reread_tries, reread_last_reason, reread_answer,
--   reread_at) ON public.self_now_sitting FROM orion_readonly;
