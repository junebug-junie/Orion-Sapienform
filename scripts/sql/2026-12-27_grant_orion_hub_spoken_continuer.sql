-- Let Hub write and finish its rows about "Heard you.", one for each message Juniper speaks.
-- The same right is in scripts/sql/2026-12-11_create_role_orion_hub.sql. Not a migration. Idempotent.
-- WAITS FOR JUNIPER'S YES. Apply AFTER services/orion-sql-db/manual_migration_hub_spoken_continuer_v1.sql (it makes the
-- table) and BEFORE restarting orion-hub. Without it the clip still plays, no row is stored, and the time to first sound
-- can not be measured.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.hub_spoken_continuer TO orion_hub;
COMMIT;
-- Undo: REVOKE ALL ON public.hub_spoken_continuer FROM orion_hub;
-- Verify (expect t): SELECT has_table_privilege('orion_hub', 'public.hub_spoken_continuer', 'INSERT');
