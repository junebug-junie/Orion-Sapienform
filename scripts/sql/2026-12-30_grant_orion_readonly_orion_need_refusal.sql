-- Let Orion read which of their needs rose and made no offer, and which rule held
-- (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md, "Refused rises"). dig want <id> reads it.
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_need_refusal_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_orion_need_refusal.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column: the reasons are the rules that hold for every need alike.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (need, need_ref, reason, first_at, last_at, passes) ON public.orion_need_refusal TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_need_refusal FROM orion_readonly;
