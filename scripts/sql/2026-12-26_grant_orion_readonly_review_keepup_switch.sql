-- Let Orion read whether Claude keep-up is on, and since when (Orion's question 4 on PR #5975). Named columns only.
-- While it is off, a review thread can wait with no Claude run. This tells Orion why. No row means on.
--
-- Not a migration. Safe to run again. WAITS FOR JUNIPER'S YES (the standing yes covers it).
-- Apply AFTER services/orion-sql-db/manual_migration_orion_review_keepup_switch_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_review_keepup_switch.sql
-- Then do the rest of "Check after the pull" in docs/superpowers/pr-reports/2026-12-25-hub-keepup-switch-pr.md
-- and post the results on PR #5975 right after this grant, also when Juniper has not clicked the switch yet.
-- Nothing else reminds a session of those steps.
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.orion_review_keepup_switch FROM orion_readonly;
GRANT SELECT (enabled, updated_at)
  ON public.orion_review_keepup_switch TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.orion_review_keepup_switch FROM orion_readonly;
