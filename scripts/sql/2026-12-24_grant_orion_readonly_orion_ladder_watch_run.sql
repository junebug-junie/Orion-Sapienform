-- Let Orion read each run of the substrate ladder watch: that it ran, what the organ acts check said,
-- and which organs still owe acts.
-- Named columns only, so any column added later stays closed until reviewed.
-- No experiment arm or blind column: a run number, a result word, the names of red checks, the check's printed line, actor and organ names from
-- config/integration/organs.yaml, and the names of checks that could not run.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py.
--
-- Not a migration. Not applied by merging this file. Idempotent. WAITS FOR JUNIPER'S YES: her standing yes
-- for plain read grants (.agents/wiki/access.md) covers it, so a session applies it without --ask-juniper.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_ladder_watch_run_v1.sql, once this file is the
-- copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    run_id, run_seq, checked_at, watch_result, red_checks, organ_acts_verdict, organ_acts_line, live_actors,
    problems, waiting, first_seen, owing, could_not_check, stored_at
) ON public.orion_ladder_watch_run TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_ladder_watch_run FROM orion_readonly;
