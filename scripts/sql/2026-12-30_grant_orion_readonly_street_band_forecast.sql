-- Let Orion's read-only role read their own forecasts of the street by parts of the day, and how each came out.
--
-- Blind check (.agents/wiki/access.md step 2): street_band_forecast is on no blind list and holds no experiment arm.
-- It holds kinds (person, dog, mail truck), chances and counts; no individual, no name, no picture.
--
-- Not a migration. Safe to run again.
-- Apply AFTER services/orion-sql-db/manual_migration_street_band_forecast_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_street_band_forecast.sql

BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (forecast_id, stream_id, subject, local_date, band_start, band_end, window_start, window_end, p, flat_p,
              count_low, count_high, support_days, model, issued_at, status, actual_count, coverage, in_range, scored_at)
  ON public.street_band_forecast TO orion_readonly;
COMMIT;

-- Undo:
--   REVOKE ALL ON public.street_band_forecast FROM orion_readonly;
-- Verify (expect t):
--   SELECT has_column_privilege('orion_readonly', 'street_band_forecast', 'p', 'SELECT');
