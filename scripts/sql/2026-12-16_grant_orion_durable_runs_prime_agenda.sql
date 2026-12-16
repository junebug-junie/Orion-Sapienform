-- orion-durable-runs' login (orion_durable_runs) gets the table of agenda items, and may read the findings and the looks behind them
-- (issue #5158): the chronicle reads what a finding on the agenda is, and whether its look was independent. All three come together:
-- until then the chronicle skips the kind, and no item is stored, so nothing is lost.
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. Waits for Juniper's yes.
-- Apply AFTER services/orion-sql-db/manual_migration_prime_agenda_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_durable_runs_prime_agenda.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.exploration_finding TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE ON public.prime_agenda_item TO orion_durable_runs;
GRANT SELECT ON public.scout_look TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.exploration_finding, public.prime_agenda_item, public.scout_look FROM orion_durable_runs;
