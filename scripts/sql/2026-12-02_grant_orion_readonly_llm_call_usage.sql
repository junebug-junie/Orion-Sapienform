-- Let Orion's read-only role read the gateway's call ledger, so Orion can check the cortex routing audit
-- (docs/reports/2026-12-01-cortex-routing-audit.md, PR #4140) itself. Orion's review of #4140 found both tables
-- denied. Issue #4164. Waits on Juniper's yes before it is applied.
--
-- Checked live 2026-12-02 as postgres (has_table_privilege('orion_readonly', ..., 'SELECT')):
--   llm_call_usage         f -> GRANT. One row per model call through orion-llm-gateway: holder (the calling
--                              service), path, route, model, verb, tokens, timings, correlation id. No prompt
--                              or reply text. No experiment arm column.
--   compression_artifacts  f -> GRANT. graph-compression's region summaries (ids, graph URI, salience, trust
--                              tier, version). 0 rows today (#4139).
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
--
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-02_grant_orion_readonly_llm_call_usage.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT ON public.llm_call_usage TO orion_readonly;
GRANT SELECT ON public.compression_artifacts TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.llm_call_usage, public.compression_artifacts FROM orion_readonly;
--
-- Verify, as orion_readonly (expect two counts):
--   docker exec orion-athena-sql-db psql -U orion_readonly -d conjourney -Atc "select count(*) from llm_call_usage; select count(*) from compression_artifacts"
