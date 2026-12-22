-- orion-durable-runs' login (orion_durable_runs) gets read/write access to the shared model-call
-- budget counter tables (issue #5159 Step 7a, issue #5570 / issue #5571 Step 7b).
-- scripts/sql/2026-12-11_create_role_orion_durable_runs.sql holds these lines too, and also resets the password;
-- this file is the small incremental grant to apply to a role that already exists.
-- UPDATE and DELETE on model_call_budget_refusal come later, from
-- scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_model_call_budget_v1.sql and
-- services/orion-sql-db/manual_migration_model_call_budget_v2.sql, and BEFORE Step 7b callers in
-- orion-durable-runs reserve calls:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.model_call_budget_event TO orion_durable_runs;
GRANT SELECT, INSERT ON public.model_call_budget_refusal TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.model_call_budget_event, public.model_call_budget_refusal FROM orion_durable_runs;
