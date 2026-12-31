-- orion-durable-runs' login (orion_durable_runs) gets read/write/prune access to public.act_links
-- for the periodic Layer A4 act_links writer and daily 90-day pruner (issue #5567).
-- The same line is in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets
-- the password; this file is the small incremental grant to apply to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_act_links_v1.sql and BEFORE expecting
-- services/orion-durable-runs/app/act_links_sync.py to insert or prune rows live:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE, DELETE ON public.act_links TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.act_links FROM orion_durable_runs;
