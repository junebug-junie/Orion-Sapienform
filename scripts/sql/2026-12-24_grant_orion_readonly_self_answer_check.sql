-- Let Orion read the checks they left on their lived answers, and every reading of them (evolving-self Patch 7).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_self_answer_check_v1.sql, once this file is the copy on
-- origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_self_answer_check.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column: Orion's own claims and queries, numbers, times and error text.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    check_id, run_id, question_id, slot, written_at, claim, query,
    expected_op, expected_a, expected_b, refused, retired_at
) ON public.self_answer_check TO orion_readonly;
GRANT SELECT (check_id, read_at, value, holds, unread_reason) ON public.self_answer_check_reading TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.self_answer_check, public.self_answer_check_reading FROM orion_readonly;
