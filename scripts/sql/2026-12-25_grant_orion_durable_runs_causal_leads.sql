-- orion-durable-runs' login (orion_durable_runs) reads the causal leads: what moves together with a thing Orion keeps guessing
-- wrong (services/orion-durable-runs/app/expecting_threads.py). Read only. Without it the thread says the leads could not be read.
-- The same line is in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file is the
-- small one to apply to a role that already exists. Not a migration. Idempotent. Juniper's yes to the deploy covers it: the pull
-- after the merge applies the same right by itself (PR #5778).
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-25_grant_orion_durable_runs_causal_leads.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.causal_geometry_snapshots TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.causal_geometry_snapshots FROM orion_durable_runs;
