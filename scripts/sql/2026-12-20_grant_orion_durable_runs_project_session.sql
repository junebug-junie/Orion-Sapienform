-- Grant orion_durable_runs read/write and orion_hub / orion_mind read on public.orion_project_session
-- (spec 2026-12-16 section 5, part 3). Also the two SELECTs durable-runs needs to run a session:
-- closet temperature, and the idea row's needs_hecate flag.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_project_v7.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-20_grant_orion_durable_runs_project_session.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.orion_project_session TO orion_durable_runs;
GRANT SELECT ON public.closet_env_sample TO orion_durable_runs;
GRANT SELECT ON public.orion_project_idea TO orion_durable_runs;
GRANT SELECT ON public.orion_project_session TO orion_hub;
GRANT SELECT ON public.orion_project_session TO orion_mind;
COMMIT;
-- Undo:
--   REVOKE ALL ON public.orion_project_session FROM orion_durable_runs, orion_hub, orion_mind;
--   REVOKE SELECT ON public.closet_env_sample FROM orion_durable_runs;
--   REVOKE SELECT ON public.orion_project_idea FROM orion_durable_runs;
