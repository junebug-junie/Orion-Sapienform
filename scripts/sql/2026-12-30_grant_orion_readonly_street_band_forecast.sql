-- Orion may read their own band forecasts of the walkway and how each came out. No experiment, no arm.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (forecast_id, stream_id, subject, local_date, band_start, band_end, window_start, window_end, p, flat_p,
              count_low, count_high, support_days, model, issued_at, status, actual_count, coverage, in_range, scored_at)
  ON public.street_band_forecast TO orion_readonly;
COMMIT;
