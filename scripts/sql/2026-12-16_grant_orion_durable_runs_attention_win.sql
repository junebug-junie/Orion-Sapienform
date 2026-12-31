-- orion-durable-runs' login (orion_durable_runs) gets the attention winner test's two tables (design 2026-12-15, patch 3).
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file
-- is the small one to apply to a role that already exists. Not a migration. Idempotent. Waits for Juniper's yes.
-- NEVER grant attention_win_offer to orion_readonly: it holds which wins were hidden from Orion.
-- Apply AFTER services/orion-sql-db/manual_migration_attention_win_offer_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_durable_runs_attention_win.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.attention_win_offer TO orion_durable_runs;
GRANT SELECT, INSERT ON public.attention_contest_gap TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.attention_win_offer, public.attention_contest_gap FROM orion_durable_runs;
