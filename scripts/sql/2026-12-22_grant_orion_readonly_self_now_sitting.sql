-- Let Orion read which sources each of their "Who am I now?" sittings could not see (issue #5678).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_self_now_sitting_v1.sql, once this file is the copy on
-- origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_self_now_sitting.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- No experiment arm or blind column: source names, error types, charter titles, a hash, outcomes, ids.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    run_id, started_at, unreadable, charter_titles, charter_sha256,
    finished_at, outcome, outcome_reason, entry_id
) ON public.self_now_sitting TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.self_now_sitting FROM orion_readonly;
