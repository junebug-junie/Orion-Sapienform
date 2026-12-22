-- orion-sql-writer's login (orion_sql_writer) loses its access to public.act_links.
-- PR #5583 moved the only act_links writer to orion-durable-runs
-- (services/orion-durable-runs/app/act_links_sync.py). The registry
-- (config/integration/postgres_table_writers.yaml) no longer lists public.act_links for
-- orion-sql-writer, and no sql-writer code reads or writes it. This file replaces
-- 2026-12-20_grant_orion_sql_writer_act_links.sql, which granted what the registry has dropped.
-- Until this runs, scripts/check_postgres_live_drift.py reports an extra grant:
--   orion_sql_writer: DELETE/INSERT/SELECT/UPDATE on public.act_links
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql, so a writer exists.
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-21_revoke_orion_sql_writer_act_links.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE ALL ON public.act_links FROM orion_sql_writer;
COMMIT;
-- Undo: GRANT SELECT, INSERT, UPDATE, DELETE ON public.act_links TO orion_sql_writer;
