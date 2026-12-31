-- How far along the attention winner test is (issue #5339): orion-durable-runs writes it, Orion reads it.
-- Juniper said yes to the rounded total on 2026-12-17. Not a migration. Idempotent. Apply AFTER
-- services/orion-sql-db/manual_migration_attention_test_progress_v1.sql and BEFORE deploying orion-durable-runs:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-17_grant_attention_test_progress.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list: no arm, no win, no source, no exact count. attention_win_offer stays closed to orion_readonly.
-- The whole table, not named columns: it was made only for Orion to read, and the live check sees whole-table grants only. Never add
-- a column here that Orion may not see.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.attention_test_progress TO orion_durable_runs;
GRANT SELECT ON public.attention_test_progress TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.attention_test_progress FROM orion_durable_runs, orion_readonly;
