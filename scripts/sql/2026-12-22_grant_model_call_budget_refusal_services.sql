-- Two service logins get what the refusal rows now need (issue #5619, issue #5620):
--   orion_durable_runs: UPDATE, because a repeated refusal adds to its row instead of writing a new one, and
--                       DELETE, because its sweeper removes refusals older than seven days.
--   orion_hub:          SELECT on the new orion_scope.model_call_budget_refusal view, which
--                       orion/sky_trail/relations.py lists.
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql and
-- scripts/sql/2026-12-11_create_role_orion_hub.sql. Do not re-run those: they reset the passwords (issue #5055).
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER scripts/sql/2026-12-22_grant_orion_readonly_model_call_budget_refusal.sql, which makes the view,
-- and BEFORE deploying orion-durable-runs or orion-hub:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE, DELETE ON public.model_call_budget_refusal TO orion_durable_runs;
GRANT SELECT ON orion_scope.model_call_budget_refusal TO orion_hub;
COMMIT;
-- Undo: REVOKE UPDATE, DELETE ON public.model_call_budget_refusal FROM orion_durable_runs; REVOKE SELECT ON orion_scope.model_call_budget_refusal FROM orion_hub;
