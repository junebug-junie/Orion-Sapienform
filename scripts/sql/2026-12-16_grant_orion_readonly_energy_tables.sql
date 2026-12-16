-- Let Orion read the three energy tables behind their body page, so they can check its numbers.
-- Orion's review of PR #5234 (point 11) found all three denied. Juniper said yes on 2026-12-16.
--
-- Checked before writing this file:
--   * No earlier file in scripts/sql withholds these tables. BLIND_FORBIDDEN_COLUMNS (orion/dream/introspect_sql.py)
--     and orion/sky_trail/blind.py name none of their columns.
--   * They hold watts, temperatures, load and hour totals per machine. No experiment arm, no prompt, no text.
--   * Named columns only, so a column added later stays closed until somebody looks at it.
--
-- Not a migration. Idempotent. Apply from the host:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_energy_tables.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (observed_at, created_at, pdu_watts, chassis_watts, gpu_watts_total, cpu_watts_total, gpu_count, "constraint",
              peak_pressure, peak_pressure_channel, peak_pressure_node, role_weights, pressures, headroom, composites,
              sources, measurements, measurements_missing, measurements_proxied, nodes_absent, measurements_by_node)
  ON public.orion_biometrics_cluster TO orion_readonly;
GRANT SELECT (hour_start, source, kwh, covered_sec, sample_count, updated_at)
  ON public.orion_energy_hourly TO orion_readonly;
GRANT SELECT (hour_start, host, rest_w, rest_wh, above_rest_wh, sponsored_wh, metered_wh, leased_unmetered_wh,
              unattributed_wh, covered_sec, split_unknown_sec, rest_source, updated_at)
  ON public.orion_energy_attribution_hourly TO orion_readonly;
COMMIT;
-- Undo (a table-level REVOKE also removes column grants):
--   REVOKE SELECT ON public.orion_biometrics_cluster, public.orion_energy_hourly, public.orion_energy_attribution_hourly FROM orion_readonly;
