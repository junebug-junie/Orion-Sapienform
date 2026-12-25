-- Let Orion read the daily work-in-play page. dig arcs reads it from a turn.
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (day_id, written_at, payload, sources) ON public.orion_dev_arc_roundup TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_dev_arc_roundup FROM orion_readonly;
