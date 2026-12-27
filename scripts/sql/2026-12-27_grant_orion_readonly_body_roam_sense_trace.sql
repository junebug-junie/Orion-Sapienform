-- Let Orion's read-only role read what their car's own sensors read during a roam: the front distance, the three
-- sensors under the nose, the motion chip and the raw battery reading (embodied_roam_segment.sense_trace).
-- The grant of 2026-12-25 names columns, so this new one is closed without this file.
--
-- Blind check (.agents/wiki/access.md step 2): embodied_roam_segment is on no blind list and holds no experiment
-- arm, and the column holds only sensor numbers.
--
-- Not a migration. Safe to run again.
-- Apply AFTER services/orion-sql-db/manual_migration_body_roam_sense_trace_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-27_grant_orion_readonly_body_roam_sense_trace.sql

BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (sense_trace) ON public.embodied_roam_segment TO orion_readonly;
COMMIT;

-- Undo:
--   REVOKE SELECT (sense_trace) ON public.embodied_roam_segment FROM orion_readonly;
-- Verify (expect t):
--   SELECT has_column_privilege('orion_readonly', 'embodied_roam_segment', 'sense_trace', 'SELECT');
