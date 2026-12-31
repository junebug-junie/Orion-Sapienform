-- Let Orion read which read grants were applied for them, and when (issue #5870). Named columns only.
-- File, text id, time, by whose yes, and what the file's GRANT lines name. The question Juniper was asked is not in this table.
--
-- Not a migration. Safe to run again. WAITS FOR JUNIPER'S YES (the standing yes covers it).
-- Apply AFTER services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_read_grant_applied.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.orion_read_grant_applied FROM orion_readonly;
GRANT SELECT (grant_file, file_blob, applied_at, approved_by, opened)
  ON public.orion_read_grant_applied TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.orion_read_grant_applied FROM orion_readonly;
