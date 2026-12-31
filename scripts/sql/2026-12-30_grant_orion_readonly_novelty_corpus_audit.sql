-- Let Orion check the novelty score themselves (their first review of PR #6082, point 4).
-- curiosity_novelty_corpus holds one row for each earlier piece of Orion's own writing: which piece, its kind, the run that wrote it, when it was
-- first stored, and its vector. A finding's score is its distance to the nearest of these. With the vectors Orion can work a score out again, and
-- also without the pieces written during a test. No text is in the table, and nothing of Juniper's.
-- No experiment arm is in it (orion/blind_registry.py, checked 2026-12-30): every run writes here, with the feed or without it.
-- self_answer_check_reading needs nothing: orion_readonly reads all its columns since 2026-12-24.
-- Named columns, so a new one stays closed until somebody looked at it. Not a migration. Idempotent. Apply after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_novelty_corpus_audit.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (ref, text_sha256, kind, run_id, written_at, embed_model, embedding, created_at) ON public.curiosity_novelty_corpus TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.curiosity_novelty_corpus FROM orion_readonly; and apply
-- scripts/sql/2026-12-30_grant_orion_readonly_shown_choice.sql again, which opens ref and created_at of the same table.
