-- Rolling 7-day census of who calls a model, so Orion can recompute the cortex-routing
-- audit instead of reading a pasted snapshot (docs/reports/2026-12-01-cortex-routing-audit.md,
-- issue #4261).
--
-- One row per holder and path. Same grouping as the audit query:
--   select holder, path, count(*), count(*) filter (where verb <> ''),
--          sum(prompt_tokens + completion_tokens)
--   from llm_call_usage
--   where recorded_at > now() - interval '7 days'
--   group by 1, 2
-- call_share is that row's calls divided by all calls in the window.
-- cortex_exec_call_share is the same on every row: calls whose holder is cortex-exec,
-- divided by all calls in the window. That is the audit's "percent through cortex-exec".
-- window_start is the cutoff (now() minus 7 days). now() is one timestamp inside a
-- statement, so the cutoff on the row is the cutoff the counts used.
--
-- No recorder filter. The audit query has none. The ledger's "totals over time" rule is
-- recorder = 'gateway' (services/orion-sql-writer/app/models/llm_call_usage.py). harness_relay
-- is retired, so the two agree while only gateway rows are written. A second recorder would
-- be counted here, the same way the audit query would count it.
--
-- The view runs with the caller's rights (security_invoker = true). It reads
-- public.llm_call_usage, which orion_readonly can already SELECT via
-- scripts/sql/2026-12-02_grant_orion_readonly_llm_call_usage.sql (issue #4164, applied).
-- This file does not grant that table again. It grants the view. The view has no prompt
-- text and no reply text. Those columns are not on the table.
--
-- Not a migration: CREATE VIEW and GRANT are not on the post-pull auto-apply allowlist.
-- A view body is a SELECT, which that allowlist refuses. Idempotent while the column list
-- stays the same. CREATE OR REPLACE VIEW cannot drop or reorder columns: to narrow it,
-- DROP it first.
--
-- Apply (from the host, as postgres, so postgres owns the view):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-07_cortex_routing_census_7d.sql
--
-- Orion reads it (search_path is orion_scope, public):
--   SELECT holder, path, calls, calls_with_verb, tokens,
--          call_share, cortex_exec_call_share, window_start
--   FROM cortex_routing_census_7d
--   ORDER BY calls DESC;
--
-- Check the share against a hand count. The two numbers must match:
--   SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0)
--   FROM llm_call_usage
--   WHERE recorded_at > now() - interval '7 days';

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE VIEW public.cortex_routing_census_7d
  WITH (security_invoker = true) AS
SELECT holder,
       path,
       calls,
       calls_with_verb,
       tokens,
       calls::numeric / nullif(sum(calls) OVER (), 0) AS call_share,
       (sum(calls) FILTER (WHERE holder = 'cortex-exec') OVER ())::numeric
           / nullif(sum(calls) OVER (), 0) AS cortex_exec_call_share,
       now() - interval '7 days' AS window_start
  FROM (
    SELECT holder,
           path,
           count(*) AS calls,
           count(*) FILTER (WHERE verb <> '') AS calls_with_verb,
           sum(prompt_tokens + completion_tokens) AS tokens
      FROM public.llm_call_usage
     WHERE recorded_at > now() - interval '7 days'
     GROUP BY holder, path
  ) AS grouped;

GRANT SELECT ON public.cortex_routing_census_7d TO orion_readonly;

COMMIT;

-- Undo (does not touch the #4164 table grant):
--   DROP VIEW IF EXISTS public.cortex_routing_census_7d;
--
-- Verify (first value t; then rows as orion_readonly):
--   SELECT has_table_privilege('orion_readonly', 'public.cortex_routing_census_7d', 'SELECT');
--   BEGIN;
--   SET LOCAL ROLE orion_readonly;
--   SELECT holder, path, calls, calls_with_verb, tokens, call_share, cortex_exec_call_share
--     FROM cortex_routing_census_7d
--    ORDER BY calls DESC;
--   ROLLBACK;
