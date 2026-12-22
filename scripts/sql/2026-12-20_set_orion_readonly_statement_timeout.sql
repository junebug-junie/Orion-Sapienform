-- Put a 5-minute ceiling on every query run as orion_readonly (issue #5366).
-- A runaway query (full-table regex sweep or cross join) as orion_readonly can otherwise
-- run indefinitely and hold snapshots or CPU on the live database.
--
-- Not a migration. Hand-applied after Juniper's yes:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql
--
-- Verify:
--   docker exec -u postgres orion-athena-sql-db psql -U postgres -d conjourney -c "SELECT rolname, rolconfig FROM pg_roles WHERE rolname = 'orion_readonly';"
-- Idempotent.

BEGIN;

SET LOCAL lock_timeout = '10s';

ALTER ROLE orion_readonly SET statement_timeout = '5min';

COMMIT;

-- Undo:
--   ALTER ROLE orion_readonly RESET statement_timeout;
