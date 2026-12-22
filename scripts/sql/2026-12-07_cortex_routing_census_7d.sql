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
-- cortex-orch is not folded into that share. Those calls stay on their own row.
-- A window with calls but no cortex-exec call gives 0, the same as the hand count, not null.
-- tokens treats a null side as 0. prompt_tokens + completion_tokens is null when either
-- side is null, and sum() then drops the whole row (both columns are nullable).
-- So tokens is a lower bound: a null side adds 0, never its real count.
-- calls_missing_tokens counts rows where either token column is null. A tokens value of 0
-- with calls_missing_tokens 0 was measured as zero. A tokens value of 0 with
-- calls_missing_tokens equal to calls means no token figure was stored. Base rate on
-- 2026-12-08: 692 of 54,420 calls (1.3%), 288 of them on http:anthropic and 47 on
-- cortex-exec. No group had tokens 0 with real calls. A small missing count is normal.
-- token_share is that row's tokens divided by all tokens in the window, with the same
-- coalesce, so it is a share of the lower bound. It is a share of metered tokens, not of cost.
-- token_share null on every row means sum(tokens) is 0: no call in the window stored a token
-- figure. Look at the recorder; call_share is still valid. A row with calls_missing_tokens above
-- 0 is a lower bound, and every token_share is divided by a total short by those calls. The
-- rows stay in: dropping them would also drop their metered tokens and calls. Normal band for
-- http:anthropic is 0.77 to 0.85 (docs/reports/2026-12-01-cortex-routing-audit.md).
-- holder on a bus call is the source.name the caller put on its envelope. A service that
-- renames itself shows up as a new holder, with no change in behavior.
-- window_start is now() minus 7 days. window_end is now(). now() is one timestamp inside
-- a statement, so both edges are the clock the counts used. The row filter is
-- recorded_at > window_start AND recorded_at <= window_end.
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
-- Not a migration: CREATE VIEW and GRANT are not on the post-pull migration allowlist.
-- A view body is a SELECT, which that allowlist refuses. The sky-trail READONLY_VIEW step
-- (scripts/check_orion_readonly_view_live.py) applies orion_scope.substrate_action_outcomes
-- only. It does not apply this file. The post-pull CENSUS_VIEW step
-- (scripts/check_cortex_census_view_live.py --deploy, kill switch
-- ORION_POST_PULL_CENSUS_VIEW) applies this file when the view is missing or
-- orion_readonly cannot SELECT it (issue #4639). Idempotent while the column list
-- stays the same. CREATE OR REPLACE VIEW cannot drop or reorder columns: to narrow
-- it, DROP it first. New columns go at the end.
--
-- Apply (from the host, as postgres, so postgres owns the view):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-07_cortex_routing_census_7d.sql
--
-- Orion reads it (search_path is orion_scope, public):
--   SELECT holder, path, calls, calls_with_verb, tokens,
--          call_share, cortex_exec_call_share, window_start, window_end,
--          calls_missing_tokens, token_share
--   FROM cortex_routing_census_7d
--   ORDER BY calls DESC;
--
-- Proof after the apply (read-only, prints one dated ok|missing|empty|mismatch|failed line):
--   python3 scripts/check_cortex_census_view_live.py
--
-- Check the share against a hand count. The two numbers must match:
--   SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0)
--   FROM llm_call_usage
--   WHERE recorded_at > now() - interval '7 days'
--     AND recorded_at <= now();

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
       coalesce(sum(calls) FILTER (WHERE holder = 'cortex-exec') OVER (), 0)::numeric
           / nullif(sum(calls) OVER (), 0) AS cortex_exec_call_share,
       now() - interval '7 days' AS window_start,
       now() AS window_end,
       calls_missing_tokens,
       tokens::numeric / nullif(sum(tokens) OVER (), 0) AS token_share
  FROM (
    SELECT holder,
           path,
           count(*) AS calls,
           count(*) FILTER (WHERE verb <> '') AS calls_with_verb,
           sum(coalesce(prompt_tokens, 0) + coalesce(completion_tokens, 0)) AS tokens,
           count(*) FILTER (
               WHERE prompt_tokens IS NULL OR completion_tokens IS NULL
           ) AS calls_missing_tokens
      FROM public.llm_call_usage
     WHERE recorded_at > now() - interval '7 days'
       AND recorded_at <= now()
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
--   SELECT holder, path, calls, calls_with_verb, tokens,
--          call_share, cortex_exec_call_share, window_start, window_end,
--          calls_missing_tokens, token_share
--     FROM cortex_routing_census_7d
--    ORDER BY calls DESC;
--   ROLLBACK;
