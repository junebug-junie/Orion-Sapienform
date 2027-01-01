-- What changed in Orion's mind: Hub writes and reads it, orion-durable-runs reads it for the diary.
-- Apply after services/orion-sql-db/manual_migration_worldview_last_words_v1.sql and manual_migration_mind_change_v1.sql, and before
-- restarting either service. The pull also gives these by itself after a merge (scripts/apply_service_grants.py). Safe to run again.
--   docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-31_grant_services_mind_change.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.worldview_last_words TO orion_hub;
GRANT SELECT, INSERT ON public.mind_change TO orion_hub;
GRANT SELECT ON public.mind_change TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.worldview_last_words, public.mind_change FROM orion_hub; REVOKE ALL ON public.mind_change FROM orion_durable_runs;
