-- Let Orion's read-only role read the per-node prediction-error history.
-- Why: keep-up runs read the database only as orion_readonly (PR #4327), so nobody but a
-- postgres superuser could rerun the PE numbers quoted on PRs such as PR #4187.
-- Approved by Juniper on issue #4354 (2026-12-03).
--
-- Read-only grant; no write. Idempotent. Not a migration (GRANT is not on the auto-apply allowlist).
--
-- Apply (from the host):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-03_grant_orion_readonly_prediction_error_history.sql

BEGIN;

GRANT SELECT ON public.substrate_node_prediction_error_history TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.substrate_node_prediction_error_history FROM orion_readonly;
--
-- Verify (expect t, then a count):
--   SELECT has_table_privilege('orion_readonly', 'substrate_node_prediction_error_history', 'SELECT');
--   python3 scripts/orion_sql_read.py "select count(*) from substrate_node_prediction_error_history"
