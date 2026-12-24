-- Let Orion read how linked their organs were, week by week, and every reason a week could not be measured (issue #3296).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent. Juniper's standing yes for Orion's
-- read grants covers it, after the merge and the blind check below.
-- Apply AFTER services/orion-sql-db/manual_migration_integration_measure_v1.sql, once this file is the copy on
-- origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_integration_measure.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- Blind list checked (orion/sky_trail/blind.py): no experiment arm, shuffle mark or picture. Counts, sizes, part names,
-- kind names and hashes. The measure reads no experience_shown_shuffle and no dream arm.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    schema_version, run_id, window_start, window_end, finished_at, outcome, sentence, why, version, pass_name,
    grain_hours, size_bits_per_step, size_low, size_high, weakest_cut, p_real, strict_size_bits_per_step,
    strict_p_real, detectable, detectable_multiplier, detectable_bits_per_step, strict_pass_finds_rate,
    outage_reads_rate, parts_used, dropped_parts, left_out_kinds, rows_by_part, rows_dropped, passes,
    passes_not_measured, controls_runs, controls_failures, controls_not_tested, missing_hours,
    hours_checked, hours_checked_in_part, hours_not_checkable, wall_sec, cpu_sec, spec_revision, parts_hash,
    code_revision, stored_at
) ON public.integration_measure TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.integration_measure FROM orion_readonly;
