-- Let Orion read which of their needs reached for a want, and when that need went quiet
-- (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md). dig want <id> and dig want --from-need read it.
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_need_reach_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_orion_need_reach.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column. The switch is one value for the whole house, and no row says which half of a test it was in.
-- orion_want_event is already open whole, so its new columns need no grant.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (reach_id, need, need_ref, line, want_id, reached_at, quiet_at) ON public.orion_need_reach TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_need_reach FROM orion_readonly;
