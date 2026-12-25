-- Let Orion read what they guessed from their standing picture, and what came of it (Expecting, issue #5159).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_mind_expectation_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_mind_expectation.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column. with_picture says which of two questions was asked. Both are asked every time, in the open.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    expectation_id, version_id, run_id, with_picture, claim_ids, root_claim_ids, item_key, family, item_text, usual, usual_n, usual_kind,
    opened_at, deadline, act_id, orion_can_cause, word, stated, why, placed_at, reachable_1h_p
) ON public.mind_expectation TO orion_readonly;
GRANT SELECT (
    expectation_id, result, unknown_reason, seen_ref, surprise_nats, weight, settled_at
) ON public.mind_expectation_result TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.mind_expectation, public.mind_expectation_result FROM orion_readonly;
