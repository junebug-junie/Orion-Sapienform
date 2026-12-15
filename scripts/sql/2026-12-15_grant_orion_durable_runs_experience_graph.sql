-- orion-durable-runs' login (orion_durable_runs) gets the experience-graph tables (issue #5155).
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. Waits for Juniper's yes.
-- Apply AFTER services/orion-sql-db/manual_migration_experience_graph_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-15_grant_orion_durable_runs_experience_graph.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.curiosity_focus_request TO orion_durable_runs;
GRANT SELECT, INSERT ON public.experience_blind_window TO orion_durable_runs;
GRANT SELECT, INSERT ON public.experience_edge TO orion_durable_runs;
GRANT SELECT, INSERT, DELETE ON public.experience_shown_shuffle TO orion_durable_runs;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.working_context_snapshot TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.curiosity_focus_request, public.experience_blind_window, public.experience_edge, public.experience_shown_shuffle, public.working_context_snapshot FROM orion_durable_runs;
