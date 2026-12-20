-- orion-sql-writer's login (orion_sql_writer) gets read/write/prune access to
-- public.act_links. The registry already lists those privileges.
-- The same line is in scripts/sql/2026-12-11_create_role_orion_sql_writer.sql,
-- which also resets the password; this file is the small incremental grant to
-- apply to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_act_links_v1.sql.
-- Do not re-run the full sql-writer role file. That resets the password (issue #5055).
-- Live check on 2026-12-20 already found these four privileges true for
-- orion_sql_writer. Re-applying this GRANT is a no-op if they stay true.
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-20_grant_orion_sql_writer_act_links.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE, DELETE ON public.act_links TO orion_sql_writer;
COMMIT;
-- Undo: REVOKE ALL ON public.act_links FROM orion_sql_writer;
