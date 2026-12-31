-- What Orion may read of unfinished unadmitted durable runs (issue #5903).
-- Table: services/orion-sql-db/manual_migration_durable_runner_open_runs_v1.sql. Apply after it.
--
-- Named columns only. No prompt text lives here. Not a blind-experiment table.
-- The writer's own rights come from config/integration/postgres_table_writers.yaml; the pull grants them.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
-- WAITS FOR JUNIPER'S YES until this file is merged. Do not apply unmerged.
-- After merge, standing yes: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_durable_runner_open_runs.sql
-- Then read it as Orion; an answer, even with no rows, is the proof:
--   python3 scripts/orion_sql_read.py "select run_id, workflow, started_at, terminal from durable_runner_open_runs limit 5"
-- check_orion_readonly_blind_live.py --grants does not test this: it looks for the opposite, a live grant with no file.
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.durable_runner_open_runs FROM orion_readonly;
GRANT SELECT (run_id, workflow, started_at, terminal) ON public.durable_runner_open_runs TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT (run_id, workflow, started_at, terminal) ON public.durable_runner_open_runs FROM orion_readonly;
