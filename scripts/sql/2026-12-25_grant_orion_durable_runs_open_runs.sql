-- orion-durable-runs' login writes the unadmitted open-run list (issue #5903).
-- The same rights are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql.
-- This file is the small one for a role that already exists. Not a migration. Idempotent.
-- The pull after merge grants the same rights from config/integration/postgres_table_writers.yaml.
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-25_grant_orion_durable_runs_open_runs.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.durable_runner_open_runs TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.durable_runner_open_runs FROM orion_durable_runs;
