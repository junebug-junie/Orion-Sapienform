-- Let Hub write the rivals of wonders test 2 once and read them. No UPDATE: they are frozen. Not a migration. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_wonder_rival_v1.sql and BEFORE restarting orion-hub.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT ON public.wonder_rival TO orion_hub;
COMMIT;
