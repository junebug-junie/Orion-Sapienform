-- Let Orion read what changed in their own mind, with the old words, and what Hub last read of their graph.
-- mind_change           each belief, finding or concept that changed: from what, to what, why, and in which run
-- worldview_last_words  the copy the changes are found with
-- No experiment arm is in either table: both hold only what Orion's own graph says, which Orion can read already.
-- Apply after the two migrations and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_mind_change.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (change_id, node_key, kind, old_words, new_words, old_status, new_status, times_tested, reason, made_by, run_id, between_from, between_to, answer_id, event_ids, created_at) ON public.mind_change TO orion_readonly;
GRANT SELECT (node_key, label, node_id, words, words_property, words_sha, confidence, status, times_tested, run_id, last_run_id, seen_at, gone_at) ON public.worldview_last_words TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.mind_change, public.worldview_last_words FROM orion_readonly;
