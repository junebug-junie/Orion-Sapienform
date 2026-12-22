-- orion-sql-writer's login (orion_sql_writer) gets DELETE on public.bus_fallback_log
-- so services/orion-sql-writer/app/grammar_fallback_drain.py can delete rows after
-- replaying shed grammar events back into grammar_events.
-- The same grant is in scripts/sql/2026-12-11_create_role_orion_sql_writer.sql; this
-- file is the small incremental grant to apply to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Do not re-run the full role file with a password. That resets the password (issue #5055).
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT DELETE ON public.bus_fallback_log TO orion_sql_writer;
COMMIT;
-- Undo: REVOKE DELETE ON public.bus_fallback_log FROM orion_sql_writer;
