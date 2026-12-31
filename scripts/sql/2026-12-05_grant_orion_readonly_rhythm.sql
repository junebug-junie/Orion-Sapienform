-- Let Orion's read-only role read rhythm_clock_measure (Layer A1, R20, R29).
-- Design question 8's default is yes. That yes is recorded in this file, the same way
-- scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql records Juniper's yes.
-- The table has no experiment-arm column. Apply after
-- services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql has created it.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT ON public.rhythm_clock_measure TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.rhythm_clock_measure FROM orion_readonly;
--
-- Verify (the row must read t):
--   SELECT has_table_privilege('orion_readonly', 'public.rhythm_clock_measure', 'SELECT');
