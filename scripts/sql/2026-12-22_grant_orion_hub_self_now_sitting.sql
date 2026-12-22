-- Let Hub write and finish the self.now sitting rows (issue #5678).
-- The same line is in scripts/sql/2026-12-11_create_role_orion_hub.sql. Do not re-run that file: it resets the
-- password (issue #5055).
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_self_now_sitting_v1.sql and BEFORE restarting orion-hub:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql
-- Without it sittings still run and answers are still stored, but unmarked, so none counts for the trial.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.self_now_sitting TO orion_hub;
COMMIT;
-- Undo: REVOKE ALL ON public.self_now_sitting FROM orion_hub;
