-- orion-durable-runs' login (orion_durable_runs) gets prime_thought_attention (attention winner design, patch 3 first half).
-- The same line is in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. Waits for Juniper's yes.
-- Apply AFTER services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT ON public.prime_thought_attention TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.prime_thought_attention FROM orion_durable_runs;
