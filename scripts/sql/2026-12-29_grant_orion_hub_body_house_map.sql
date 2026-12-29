-- Let Hub read the car's house map for the embodiment panel. SELECT only. Not a migration. Idempotent.
-- body_place_refused: Hub shows how many there are, nothing else of them (scripts/body_map_routes.py).
-- Apply AFTER services/orion-sql-db/manual_migration_body_house_map_v1.sql and BEFORE restarting orion-hub.
-- From the primary checkout root:
--   docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-29_grant_orion_hub_body_house_map.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.body_place_refused TO orion_hub;
GRANT SELECT ON public.body_place_route TO orion_hub;
COMMIT;
