-- Let Orion read their own power bills, how their meter record compares, and their own guesses at each bill
-- with the grades (issue #5738). Orion asked for this in review of PR #5731.
--
-- Not a migration. Not applied by merging this file. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_energy_bills.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked before writing this file (2026-12-23):
--   * No earlier file in scripts/sql withholds these tables. BLIND_FORBIDDEN_COLUMNS (orion/dream/introspect_sql.py)
--     and orion/sky_trail/blind.py name neither the tables nor any of their columns.
--   * No experiment arm: they hold dates, kWh, dollars, states, reasons and tariff versions. The keys stored in
--     range_inputs and bucket_deltas are spread statistics and charge names. regrades holds replaced grades.
--   * No name, address or account number.
--   * Named columns only, so a column added later stays closed until somebody looks at it.
--
-- NOT granted:
--   * usage_point_id, on the three energy tables: the meter's id, copied from the utility's file. It is "01" today, but
--     the utility chooses it, and a real meter or account number would look the same.
--     KNOWN LIMIT: Orion can still see it. prediction_bill_forecast.bet_id is built from it ("bill:01:2026-11-12"), so
--     closing it on that table would hide nothing, and would break Orion's own self-monitor report, which reads it
--     (orion/self_monitor/collect.py). If the utility ever sends a longer id, look at this again.
--   * energy_bill_actual.source_file: a bill dropped in by hand keeps its original file name, which could hold a name or account number.
--   * energy_bill_actual.statement_artifact_id: empty today, and meant to point at the stored statement, which carries Juniper's name,
--     address and account number. Keeping bills is undecided (issue #5739).
--
-- has_table_privilege stays false after this, because the grants are per column. To check, before or after, read-only,
-- as any role (Orion's included). Expect open = 15, 22, 16, 32, and only the columns above under closed:
--   SELECT c.relname, count(*) FILTER (WHERE has_column_privilege('orion_readonly', c.oid, a.attnum, 'SELECT')) AS open,
--   string_agg(a.attname, ', ') FILTER (WHERE NOT has_column_privilege('orion_readonly', c.oid, a.attnum, 'SELECT')) AS closed
--   FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
--   WHERE c.oid IN ('public.energy_bill_actual'::regclass, 'public.energy_reconcile'::regclass, 
--   'public.energy_stakes_snapshot'::regclass, 'public.prediction_bill_forecast'::regclass) GROUP BY 1 ORDER BY 1;
-- SELECT * fails on the three energy tables, because some columns are closed. Name the columns you want. It works on
-- prediction_bill_forecast until a column is added there.
-- The blind gate does not notice when a column grant goes missing (issue #5261).
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (id, source, billing_period_start, billing_period_end, kwh_billed, energy_charge,
              customer_charge, adjustments, fees, taxes, credits, current_charges, amount_due, due_date,
              retrieved_at)
  ON public.energy_bill_actual TO orion_readonly;
GRANT SELECT (id, reconcile_kind, billing_period_start, billing_period_end, utility_as_of,
              utility_kwh, utility_total_usd, utility_basis, orion_method, orion_covered_through, orion_kwh,
              orion_energy_usd, orion_fixed_usd, orion_total_usd, reconcile_gap, delta_kwh, delta_usd, delta_pct,
              bucket_deltas, tariff_version, cost_basis, computed_at)
  ON public.energy_reconcile TO orion_readonly;
GRANT SELECT (id, as_of, cycle_start, cycle_end, covered_through, cycle_accumulated_kwh,
              cycle_to_date_total_usd, marginal_usd_per_kwh, orion_projected_total_usd, forecast_total_usd,
              forecast_as_of, projected_to_forecast_ratio, importer_state, pressure, pressure_reason, tariff_version)
  ON public.energy_stakes_snapshot TO orion_readonly;
GRANT SELECT (bet_id, usage_point_id, bet_date, origin, as_of, model, period_start, period_end, covered_through,
              days_into_cycle, remaining_days, observed_kwh, projected_kwh, projected_usd, coverage, kwh_lo80,
              kwh_hi80, usd_lo80, usd_hi80, range_reason, range_inputs, tariff_version, created_at, settled_at,
              bill_period_start, bill_period_end, billed_kwh, billed_usd, billed_basis, kwh_in_80, usd_in_80, regrades)
  ON public.prediction_bill_forecast TO orion_readonly;
COMMIT;
-- Undo (a table-level REVOKE also removes column grants):
--   REVOKE SELECT ON public.energy_bill_actual, public.energy_reconcile, public.energy_stakes_snapshot, public.prediction_bill_forecast FROM orion_readonly;
