-- What Orion set for the start of their own runs: Hub writes and reads it, orion-thought reads the choices for one stance line.
-- Apply after services/orion-sql-db/manual_migration_orion_shown_choice_v1.sql and before restarting either service. The pull
-- also gives these by itself after a merge (scripts/apply_service_grants.py). Safe to run again. Not a migration.
--   docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-30_grant_services_shown_choice.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.orion_shown_choice TO orion_hub;
GRANT SELECT, INSERT ON public.orion_shown_run TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_shown_desk TO orion_hub;
GRANT SELECT ON public.orion_shown_choice, public.orion_shown_desk TO orion_thought;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_shown_choice, public.orion_shown_run, public.orion_shown_desk FROM orion_hub, orion_thought;
