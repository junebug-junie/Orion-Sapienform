-- ORION-MIGRATION-REQUIRED-BY: none (loosening a column leaves nothing the deploy gate can look for; apply by hand before orion-durable-runs)
-- Noticing a feeling (docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md): with
-- FEELING_NOTICED_ENABLED on there is no daily limit on stored feeling changes, so a count of what the
-- limit blocked has no value. It must read empty, not 0. Old days keep their numbers.
-- Only loosens one column: no row is read or changed. Without it every rollup write of that day fails
-- (feeling_rollup_write_failed); changes are still stored.
-- Apply AFTER manual_migration_feeling_daily_rollup_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_feeling_daily_rollup_no_limit_v1.sql
-- Idempotent; re-running is safe.
BEGIN;
ALTER TABLE feeling_daily_rollup ALTER COLUMN suppressed_by_cap DROP NOT NULL;
COMMENT ON COLUMN feeling_daily_rollup.suppressed_by_cap IS
    'Two-minute ticks on which the daily limit held a feeling change back. NULL: there was no daily limit that day.';
COMMIT;
