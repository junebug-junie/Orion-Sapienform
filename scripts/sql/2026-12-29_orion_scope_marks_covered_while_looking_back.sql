-- 2026-12-29 -- Covers code's own marks on an act while Orion looks back at it, and hides the curiosity replica's numbers.
--
-- 1. public.look_back_open: the acts Orion is being asked about today ("was it worth doing?",
--    docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md). One small table. orion-durable-runs
--    writes it when the day's sheets are made and takes a row out when that act's answer is saved. cover_until is the
--    end of that day's window, so a run that dies never leaves an act covered.
-- 2. orion_scope.grammar_acts: the view of 2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql with two changes:
--    * while an act is in look_back_open, its five result numbers are null, and a note code wrote about use or timing
--      (outcome_source resolver or expired) says that it is covered. Every other close note reads as before.
--    * on curiosity replica acts the five result numbers are null. This matches the act lookup, PR #6021.
--    Every other row and column reads as before, and the plan acts stay absent.
-- 3. orion_scope.act_downstream_use: a new view over the per-act "was it used" row. The result columns are null while
--    the act is open. Orion's role reads this view in place of the table (search_path = orion_scope, public).
--
-- An empty look_back_open covers nothing: the views then read as if the table were not there.
-- The joins are on look_back_open's primary key, so they add no row and cost one small lookup.
--
-- The table must exist BEFORE orion-durable-runs restarts with LOOK_BACK_ENABLED=true. Without it the daily run still
-- asks, and says on /health that the marks are not covered.
--
-- Not a migration: GRANT / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent. Re-running
-- scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql, scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql or
-- 2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql undoes part of this. Re-run this file after any of them.
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql
--
-- Verify:
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.act_downstream_use', 'SELECT');  -- t
--   SELECT has_table_privilege('orion_readonly', 'public.act_downstream_use', 'SELECT');       -- f
--   SELECT has_table_privilege('orion_hub', 'orion_scope.act_downstream_use', 'SELECT');       -- t
--   SELECT has_table_privilege('orion_durable_runs', 'public.look_back_open', 'INSERT');       -- t
--   SELECT count(*) FROM orion_scope.grammar_acts WHERE actor IN ('curiosity.replica', 'curiosity.replica.answer')
--      AND num_nonnulls(outcome_value, predicted, error, surprise_nats, surprise_kind) > 0;    -- 0

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS public.look_back_open (
    act_id      text PRIMARY KEY,
    opened_at   timestamptz NOT NULL DEFAULT now(),
    cover_until timestamptz NOT NULL
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.look_back_open TO orion_durable_runs;

CREATE SCHEMA IF NOT EXISTS orion_scope;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;

-- security_barrier: the row filter runs before a caller's expression, so a cast or a
-- function cannot pull a plan row's note out through an error.
CREATE OR REPLACE VIEW orion_scope.grammar_acts
  WITH (security_barrier = true) AS
SELECT a.act_id,
       a.parent_act_id,
       a.trace_id,
       a.level,
       a.actor,
       a.verb,
       a.object_ref,
       CASE
         WHEN a.actor IN ('curiosity.replica', 'curiosity.replica.answer')
          AND a.test_before LIKE 'holdback:%' THEN NULL
         ELSE a.test_before
       END AS test_before,
       a.signal_id,
       a.direction,
       a.horizon_sec,
       a.expect_basis,
       CASE WHEN o.act_id IS NOT NULL OR a.actor IN ('curiosity.replica', 'curiosity.replica.answer') THEN NULL ELSE a.predicted END AS predicted,
       a.predicted_n,
       a.cold_start,
       a.goal_ref,
       a.workspace_ref,
       a.session_id,
       a.correlation_id,
       a.opened_at,
       a.horizon_at,
       a.open_event_id,
       a.cost_json,
       CASE WHEN o.act_id IS NOT NULL OR a.actor IN ('curiosity.replica', 'curiosity.replica.answer') THEN NULL ELSE a.outcome_value END AS outcome_value,
       CASE WHEN o.act_id IS NOT NULL AND a.outcome_source IN ('resolver', 'expired') THEN NULL ELSE a.outcome_source END AS outcome_source,
       CASE
         WHEN a.actor NOT IN ('curiosity.replica', 'curiosity.replica.answer') THEN
           CASE
             WHEN o.act_id IS NOT NULL AND a.outcome_source IN ('resolver', 'expired')
             THEN 'an automatic mark, covered while Orion looks back at this act; it comes back after the answer is saved'
             ELSE a.outcome_note
           END
         WHEN regexp_replace(coalesce(a.outcome_note, ''), ' \((treated|control)(, delivered)?\)$', '')
              ~* '\ytreated\y|\ycontrol\y|\yholdback\y|\yreplica_order\y|\yarm[[:space:]]*[=:]'
         THEN NULL
         ELSE regexp_replace(a.outcome_note, ' \((treated|control)(, delivered)?\)$', '')
       END AS outcome_note,
       CASE WHEN o.act_id IS NOT NULL OR a.actor IN ('curiosity.replica', 'curiosity.replica.answer') THEN NULL ELSE a.error END AS error,
       CASE WHEN o.act_id IS NOT NULL OR a.actor IN ('curiosity.replica', 'curiosity.replica.answer') THEN NULL ELSE a.surprise_nats END AS surprise_nats,
       CASE WHEN o.act_id IS NOT NULL OR a.actor IN ('curiosity.replica', 'curiosity.replica.answer') THEN NULL ELSE a.surprise_kind END AS surprise_kind,
       a.outcome_row_id,
       a.closed_at,
       a.close_event_id,
       a.created_at,
       a.updated_at
  FROM public.grammar_acts a
  LEFT JOIN public.look_back_open o ON o.act_id = a.act_id AND o.cover_until > now()
 WHERE coalesce(a.object_ref, '') NOT LIKE 'curiosity_replica_plan:%';

REVOKE SELECT ON public.grammar_acts FROM orion_readonly;
GRANT SELECT ON orion_scope.grammar_acts TO orion_readonly;

CREATE OR REPLACE VIEW orion_scope.act_downstream_use
  WITH (security_barrier = true) AS
SELECT d.act_id,
       d.actor,
       d.verb,
       d.started_at,
       CASE WHEN o.act_id IS NOT NULL THEN 'covered_while_looking_back' ELSE d.link_status END AS link_status,
       d.link_path,
       d.output_ref,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.used END AS used,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.first_use_at END AS first_use_at,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.site END AS site,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.evidence_ref END AS evidence_ref,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.arc_id END AS arc_id,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.arc_evidence_n END AS arc_evidence_n,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE d.decision_id END AS decision_id,
       d.window_end,
       d.window_closed,
       d.refreshed_at
  FROM public.act_downstream_use d
  LEFT JOIN public.look_back_open o ON o.act_id = d.act_id AND o.cover_until > now();

REVOKE SELECT ON public.act_downstream_use FROM orion_readonly;
GRANT SELECT ON orion_scope.act_downstream_use TO orion_readonly;
-- Hub reads every scoped view (config/integration/postgres_table_writers.yaml, orion-hub reads).
GRANT SELECT ON orion_scope.act_downstream_use TO orion_hub;

COMMIT;

-- Undo: re-run scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql, then:
--   DROP VIEW IF EXISTS orion_scope.act_downstream_use;
--   GRANT SELECT ON public.act_downstream_use TO orion_readonly;
--   DROP TABLE IF EXISTS public.look_back_open;
