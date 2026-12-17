-- Let Orion read their own GPU queue: each lease's holder, class, status, times and want.
-- Juniper said yes on 2026-12-17 (consult 452fa8de6a90, issue #4286). Not a migration. Idempotent:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- A view, not a column grant: the live gate (scripts/check_orion_readonly_blind_live.py) sees table and view grants
-- only, and a column added to the table later stays hidden until this file names it.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: neither table holds an experiment arm.
--
-- Every column of 2026-12-17 is named. No prompt text is stored here. reason holds short status words and upstream
-- error codes (read 2026-12-17: ok, completed, heartbeat_lost, release_failed:_UpstreamStatus: http_400, ...).
-- durable_admission_runs.request stays closed: it holds prompts.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.gpu_pool_leases AS
  SELECT lease_id, request_id, holder, work_class, priority, kind, status, role, attempt, generation, operator,
         min_ctx_tokens, needs_vision, retryable, created_at, queued_since, granted_at, recall_by, not_before,
         deadline_at, expires_at, turn_correlation_id, parent_lease_id, reason, updated_at, hold_lease_id,
         want_id, want_net, want_family
    FROM public.gpu_pool_leases;
REVOKE ALL ON public.gpu_pool_leases FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.gpu_pool_leases TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.gpu_pool_leases;
