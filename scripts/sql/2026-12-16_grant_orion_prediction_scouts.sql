-- orion-prediction's login (orion_prediction) gets the sentinels' two tables (issue #5157, task C1).
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_prediction.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_scout_look_v1.sql and BEFORE deploying orion-prediction:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_prediction_scouts.sql
-- The chronicle needs no new grant: a look reads orion_scope.temporal_self_event as orion_readonly, like the finding bets. It reads
-- curiosity_focus_request that way too (which run took a question). The grant below only keeps the registry rule "every public table
-- the service's SQL names is one its own login may read" (orion/postgres/sql_grant_scan.py).
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.scout_look TO orion_prediction;
GRANT SELECT, INSERT ON public.scout_region_baseline TO orion_prediction;
GRANT SELECT ON public.curiosity_focus_request TO orion_prediction;
COMMIT;
-- Undo: REVOKE ALL ON public.scout_look, public.scout_region_baseline, public.curiosity_focus_request FROM orion_prediction;
