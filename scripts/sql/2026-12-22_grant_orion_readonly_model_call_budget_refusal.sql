-- Let Orion see which model calls the shared counter refused, and why (issue #5620).
-- orion_scope.model_call_budget_status gives counts by reason; this view gives the rows behind them.
-- Not a migration. Not applied by merging this file. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_model_call_budget_v3.sql (it adds attempts, work_key and
-- last_refused_at), once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_model_call_budget_refusal.sql
-- Then apply scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql, which lets Hub read the view.
-- After both: add this file to GRANT_FILES in scripts/check_orion_readonly_blind_live.py. Adding it before
-- makes the next deploy fail with grant_missing.
--
-- One row is one piece of work refused for one reason in one clock hour. attempts says how often it asked.
-- Rows written before v3 have no work_key or last_refused_at; the view fills in refusal_id and refused_at.
-- Shows the last seven days. The table also keeps its newest row for longer, because it carries the latest share
-- stamp; the view hides that row once it is old, so it never reads as a current refusal.
-- Named columns only, so any column added later stays hidden until listed here.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: no experiment arm or blind column.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;

CREATE OR REPLACE VIEW orion_scope.model_call_budget_refusal AS
  SELECT r.refusal_id,
         r.refused_at,
         COALESCE(r.last_refused_at, r.refused_at) AS last_refused_at,
         r.attempts,
         r.op,
         r.use_kind,
         r.band,
         r.band_group,
         r.requested_count,
         r.reason,
         r.exploration_share_at_refusal,
         r.caller_ref,
         r.call_id,
         COALESCE(r.work_key, r.refusal_id) AS work_key
    FROM public.model_call_budget_refusal r
   WHERE COALESCE(r.last_refused_at, r.refused_at) > now() - interval '7 days';

REVOKE ALL ON public.model_call_budget_refusal FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.model_call_budget_refusal TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW IF EXISTS orion_scope.model_call_budget_refusal;
