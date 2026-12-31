-- orion-hub's login (orion_hub) gets SELECT on public.energy_bill_actual: the Orion Energy tab lists the
-- power bills on file and checks a new one against them (scripts/energy_bill_routes.py).
-- The same line is in scripts/sql/2026-12-11_create_role_orion_hub.sql, which also resets the password;
-- this file is the small incremental grant to apply to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES. Apply before the Hub deploy.
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-22_grant_orion_hub_energy_bill_actual.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.energy_bill_actual TO orion_hub;
COMMIT;
-- Undo: REVOKE SELECT ON public.energy_bill_actual FROM orion_hub;
