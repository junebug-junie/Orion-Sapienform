-- orion-durable-runs' login (orion_durable_runs) gets the presence tables (issue #5156).
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. Waits for Juniper's yes.
-- Apply AFTER services/orion-sql-db/manual_migration_prime_presence_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_durable_runs_prime_presence.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, DELETE ON public.prime_presence_event TO orion_durable_runs;
GRANT SELECT, INSERT ON public.prime_presence_switch TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.prime_surprise_read TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.prime_presence_event, public.prime_presence_switch, public.prime_surprise_read FROM orion_durable_runs;
