-- Let Hub write and finish the rows of its Embodiment panel.
-- The same line is in scripts/sql/2026-12-11_create_role_orion_hub.sql. Not a migration. Idempotent.
-- WAITS FOR JUNIPER'S YES. Apply AFTER services/orion-sql-db/manual_migration_body_operator_request_v1.sql and BEFORE
-- restarting orion-hub. Without it the panel still works and no press is stored.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.body_operator_request TO orion_hub;
COMMIT;
-- Undo: REVOKE ALL ON public.body_operator_request FROM orion_hub;
