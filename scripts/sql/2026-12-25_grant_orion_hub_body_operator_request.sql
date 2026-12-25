-- Let Hub write and finish the rows of its Embodiment panel.
-- and read the places the car remembers. The same rights are in scripts/sql/2026-12-11_create_role_orion_hub.sql. Not a migration. Idempotent.
-- WAITS FOR JUNIPER'S YES. Apply AFTER manual_migration_body_roam_v1.sql (it makes body_place) and
-- services/orion-sql-db/manual_migration_body_operator_request_v1.sql, and BEFORE
-- restarting orion-hub. Without it the panel still works, no press is stored and the places list is empty.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.body_operator_request TO orion_hub;
GRANT SELECT ON public.body_place TO orion_hub;
COMMIT;
-- Undo: REVOKE ALL ON public.body_operator_request, public.body_place FROM orion_hub;
