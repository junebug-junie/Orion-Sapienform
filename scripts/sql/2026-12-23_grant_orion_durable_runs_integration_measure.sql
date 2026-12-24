-- orion-durable-runs' login (orion_durable_runs) writes one row a week to public.integration_measure, and reads the bus
-- record that says when a service was down (issue #3296, patch 3). Insert only: a measurement is never changed.
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. Juniper's
-- yes to the deploy covers it: the pull after the merge applies the same two rights by itself (PR #5778).
-- Apply AFTER services/orion-sql-db/manual_migration_integration_measure_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-23_grant_orion_durable_runs_integration_measure.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.bus_traffic_rollup_5m TO orion_durable_runs;
GRANT SELECT, INSERT ON public.integration_measure TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.bus_traffic_rollup_5m, public.integration_measure FROM orion_durable_runs;
