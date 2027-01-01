-- What Orion said when something came back to them: orion-durable-runs and orion-hub write it, and read how often a thing was asked.
-- Apply after services/orion-sql-db/manual_migration_mind_answer_v1.sql and before restarting either service. The pull also gives these by
-- itself after a merge (scripts/apply_service_grants.py). Safe to run again. Not a migration.
--   docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-31_grant_services_mind_answer.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT ON public.mind_answer TO orion_durable_runs;
GRANT SELECT, INSERT ON public.mind_answer TO orion_hub;
COMMIT;
-- Undo: REVOKE ALL ON public.mind_answer FROM orion_durable_runs, orion_hub;
