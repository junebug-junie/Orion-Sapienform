-- 2026-12-29 -- Covers code's own marks on an act while Orion looks back at it, and hides the curiosity replica's numbers.
--
-- 1. public.look_back_open: the acts Orion is being asked about today ("was it worth doing?",
--    docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md). One small table. orion-durable-runs
--    writes it when the day's sheets are made and takes a row out when that act's answer is saved. cover_until is the
--    end of that day's window, so a run that dies never leaves an act covered.
-- 2. orion_scope.grammar_acts: the view of 2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql with two changes:
--    * while an act is in look_back_open, its five result numbers are null and outcome_source reads covered_while_looking_back,
--      on every such act, so a null is never taken for "it produced nothing". Its close note says that it is covered, whoever closed the act:
--      "completed", "settled: ..." or "used: ..." is code's word on how it went. What Orion wrote in one of Prime's notes stays: the reason
--      after "dropped unresolved:" and the text after " | found: ". No other writer puts Orion's words in a note. Every other act's note
--      reads as before.
--    * on curiosity replica acts the five result numbers are null. This matches the act lookup, PR #6021.
--    Every other row and column reads as before, and the plan acts stay absent.
-- 3. orion_scope.act_downstream_use: a new view over the per-act "was it used" row. The result columns are null while
--    the act is open. Orion's role reads this view in place of the table (search_path = orion_scope, public).
-- 4. The other copies of the same marks, covered for the same acts and the same time:
--    * orion_scope.curiosity_run_outcomes: a new view, matched by run id. realized_nats is null and unknown_reason reads
--      covered_while_looking_back; per_prior loses each belief's nats and keeps its before and after. Orion's role reads it in
--      place of the table.
--    * orion_scope.substrate_action_outcomes: the view of 2026-12-24_hide_cooling_arm_markers.sql, matched by dispatch_id (the act id).
--      What was seen, predicted and learned is null, and surprise_kind reads covered_while_looking_back.
--    * orion_scope.temporal_self_event: the view of the same file, matched by payload act_id on action_outcome rows. verdict reads
--      covered_while_looking_back, surprise_nats is null, and the payload says under "hidden" what is missing.
--    Every other row, and every blinding of the cooling experiment, reads as in that file.
--
-- An empty look_back_open covers nothing: the views then read as if the table were not there.
-- The joins are on look_back_open's primary key (by run id: at most one row), so they add no row and cost one small lookup.
--
-- The table must exist BEFORE orion-durable-runs restarts with LOOK_BACK_ENABLED=true. Without it the daily run still
-- asks, and says on /health that the marks are not covered.
--
-- Not a migration: GRANT / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent. Re-running
-- scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql, scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql or
-- 2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql undoes part of this. So does re-running 2026-12-24_hide_cooling_arm_markers.sql, 2026-11-30_grant_orion_readonly_sky_trail_hops.sql,
-- 2026-11-18_blind_experiment_arms_orion_readonly.sql or 2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql. Re-run this file after any of them.
-- Apply, from this branch before the merge (it replaces views, so it needs Juniper's own yes; the door records the version, which
-- scripts/check_ready_to_pull.py looks for). After the merge the same line without --pr:
--   ORION_DEPLOY_ASK="<what changes for Orion>" python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql --ask-juniper --pr 6062
--
-- Verify:
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.act_downstream_use', 'SELECT');  -- t
--   SELECT has_table_privilege('orion_readonly', 'public.act_downstream_use', 'SELECT');       -- f
--   SELECT has_table_privilege('orion_hub', 'orion_scope.act_downstream_use', 'SELECT');       -- t
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.curiosity_run_outcomes', 'SELECT');  -- t
--   SELECT has_table_privilege('orion_readonly', 'public.curiosity_run_outcomes', 'SELECT');   -- f
--   SELECT has_table_privilege('orion_durable_runs', 'public.look_back_open', 'INSERT');       -- t
--   SELECT has_column_privilege('orion_readonly', 'public.look_back_open', 'cover_until', 'SELECT');  -- t
--   SELECT count(*) FROM orion_scope.grammar_acts WHERE actor IN ('curiosity.replica', 'curiosity.replica.answer')
--      AND num_nonnulls(outcome_value, predicted, error, surprise_nats, surprise_kind) > 0;    -- 0

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS public.look_back_open (
    act_id      text PRIMARY KEY,
    run_id      text,                          -- the curiosity run the act was, else null
    opened_at   timestamptz NOT NULL DEFAULT now(),
    cover_until timestamptz NOT NULL
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.look_back_open TO orion_durable_runs;
-- Orion may see which acts are covered now and until when (Orion's third review of PR #6062). It holds ids and times, no mark. An act that
-- is asked about a second time can be known by it, as it can from dig look-back.
GRANT SELECT (act_id, run_id, opened_at, cover_until) ON public.look_back_open TO orion_readonly;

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
       CASE WHEN o.act_id IS NOT NULL THEN 'covered_while_looking_back' ELSE a.outcome_source END AS outcome_source,
       CASE
         WHEN a.actor NOT IN ('curiosity.replica', 'curiosity.replica.answer') THEN
           CASE
             WHEN o.act_id IS NOT NULL AND a.outcome_note IS NOT NULL
             THEN 'how code says this closed is covered while Orion looks back at this act; it comes back after the answer is saved'
                  -- Orion's own part of one of Prime's notes: orion/prime/found.py own_words, word for word.
                  || coalesce('. What Orion wrote in this note: ' || nullif(nullif(btrim(
                       CASE WHEN a.actor <> 'prime' THEN NULL
                            WHEN starts_with(a.outcome_note, 'dropped unresolved: ') THEN substr(a.outcome_note, 21)
                            WHEN strpos(a.outcome_note, ' | found: ') > 0 THEN substr(a.outcome_note, strpos(a.outcome_note, ' | found: ') + 10)
                       END, E' \t\r\n'), ''), 'no reason given'), '')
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

-- The table is narrowed, not closed: the named columns hold no mark. (scripts/apply_orion_readonly_grant.py refuses a file that takes a
-- read away whole.) An unqualified name reads the view, which has every column.
REVOKE SELECT ON public.act_downstream_use FROM orion_readonly;
GRANT SELECT (act_id, actor, verb, started_at) ON public.act_downstream_use TO orion_readonly;
GRANT SELECT ON orion_scope.act_downstream_use TO orion_readonly;
-- Hub reads every scoped view (config/integration/postgres_table_writers.yaml, orion-hub reads).
GRANT SELECT ON orion_scope.act_downstream_use TO orion_hub;

CREATE OR REPLACE VIEW orion_scope.curiosity_run_outcomes
  WITH (security_barrier = true) AS
SELECT c.run_id,
       c.completed_at,
       c.turn_ok,
       CASE WHEN o.covered THEN NULL ELSE c.realized_nats END AS realized_nats,
       CASE WHEN o.covered THEN 'covered_while_looking_back' ELSE c.unknown_reason END AS unknown_reason,
       c.n_tested,
       c.n_moved,
       c.n_formed,
       c.n_moved_untested,
       c.n_unattributed,
       c.n_invalid_confidence,
       CASE WHEN o.covered AND jsonb_typeof(c.per_prior) = 'array'
            THEN (SELECT coalesce(jsonb_agg(CASE WHEN jsonb_typeof(p.item) = 'object' THEN p.item - 'nats' ELSE p.item END ORDER BY p.n), '[]'::jsonb)
                    FROM jsonb_array_elements(c.per_prior) WITH ORDINALITY AS p(item, n))
            ELSE c.per_prior END AS per_prior,
       c.revision_agreement
  FROM public.curiosity_run_outcomes c
  LEFT JOIN LATERAL (SELECT true AS covered FROM public.look_back_open l
                      WHERE l.run_id = c.run_id AND l.cover_until > now() LIMIT 1) o ON true;

REVOKE SELECT ON public.curiosity_run_outcomes FROM orion_readonly;
GRANT SELECT (run_id, completed_at, turn_ok) ON public.curiosity_run_outcomes TO orion_readonly;
GRANT SELECT ON orion_scope.curiosity_run_outcomes TO orion_readonly;
GRANT SELECT ON orion_scope.curiosity_run_outcomes TO orion_hub;

-- The cooling experiment's blinding is the one of 2026-12-24_hide_cooling_arm_markers.sql, word for word: a self_regulate row is
-- never an act that can be asked about, so the two never meet.
CREATE OR REPLACE VIEW orion_scope.substrate_action_outcomes AS
SELECT s.id,
       CASE WHEN s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.dispatch_id END AS dispatch_id, s.dispatch_frame_id,
       CASE WHEN s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.feedback_frame_id END AS feedback_frame_id,
       s.dispatch_kind, s.target_id, s.signal_id, s.direction, s.observed_at, s.created_at, s.baseline,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE s.observed_after END AS observed_after,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE s.observed_delta END AS observed_delta,
       CASE WHEN o.act_id IS NOT NULL OR s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.predicted_delta END AS predicted_delta,
       CASE WHEN o.act_id IS NOT NULL OR s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.prediction_error END AS prediction_error,
       CASE WHEN o.act_id IS NOT NULL OR s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.surprise_nats END AS surprise_nats,
       CASE WHEN o.act_id IS NOT NULL OR s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.posterior_mean END AS posterior_mean,
       CASE WHEN o.act_id IS NOT NULL OR s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.posterior_variance END AS posterior_variance,
       CASE WHEN s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.posterior_n END AS posterior_n,
       s.co_predictors, s.latency_ms,
       CASE WHEN o.act_id IS NOT NULL THEN NULL ELSE s.claim_upheld END AS claim_upheld,
       s.baseline_bin,
       CASE WHEN s.dispatch_kind = 'self_regulate' THEN NULL ELSE s.frame_dispatch_count END AS frame_dispatch_count,
       CASE WHEN o.act_id IS NOT NULL THEN 'covered_while_looking_back' ELSE s.surprise_kind END AS surprise_kind
  FROM public.substrate_action_outcomes s
  LEFT JOIN public.look_back_open o ON o.act_id = s.dispatch_id AND o.cover_until > now();
GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_readonly;

CREATE OR REPLACE VIEW orion_scope.temporal_self_event AS
  SELECT e.event_id, e.day_id, e.occurred_at, e.source_kind, e.source_table, e.source_ref, e.correlation_id,
         e.subject_ref, e.related_refs, e.label,
         CASE WHEN o.act_id IS NOT NULL THEN 'covered_while_looking_back' ELSE e.verdict END AS verdict,
         CASE WHEN o.act_id IS NOT NULL
              THEN (e.payload_json - ARRAY['arm', 'surprise_nats', 'surprise_kind', 'prediction_error', 'posterior_n', 'base_rate'])
                   || '{"hidden": "the marks code gave this act are covered while Orion looks back at it; they come back after the answer is saved"}'::jsonb
              WHEN e.payload_json ->> 'dispatch_kind' = 'self_regulate'
              THEN (e.payload_json - ARRAY['arm', 'surprise_nats', 'prediction_error'])
                   || '{"hidden": "surprise_nats and prediction_error exist, and are hidden (cooling experiment)"}'::jsonb
              WHEN e.source_kind = 'curiosity_run' AND e.payload_json ->> 'arm' = 'self_inquiry'
              THEN e.payload_json
              ELSE e.payload_json - 'arm'
         END AS payload_json,
         e.ingested_at, e.late_unfolded, e.salience,
         CASE WHEN o.act_id IS NOT NULL OR e.payload_json ->> 'dispatch_kind' = 'self_regulate' THEN NULL ELSE e.surprise_nats END AS surprise_nats
    FROM public.temporal_self_event e
    LEFT JOIN public.look_back_open o
      ON o.act_id = CASE WHEN e.source_kind = 'action_outcome' THEN e.payload_json ->> 'act_id' END AND o.cover_until > now();

COMMENT ON VIEW orion_scope.substrate_action_outcomes IS 'On rows with dispatch_kind = self_regulate, nine columns are NULL because they are hidden: they would tell which side of the cooling experiment the act was on. The values exist. The list: orion/blind_registry.py. On rows with surprise_kind = covered_while_looking_back the result columns are NULL until Orion has answered about that act.';
COMMENT ON VIEW orion_scope.temporal_self_event IS 'Where payload_json.dispatch_kind = self_regulate, surprise_nats is NULL and two payload keys are gone because they are hidden (cooling experiment). The values exist. The list: orion/blind_registry.py. Where verdict = covered_while_looking_back the marks of that act are hidden until Orion has answered about it.';

COMMIT;

-- Undo. Stopping the daily question for good includes this: until it is run, Orion reads two tables through a view and not whole.
-- It drops a table, so it needs Juniper's own yes. First LOOK_BACK_ENABLED=false and a restart of orion-durable-runs (that ends every
-- covering at once). Then, as postgres on conjourney, these two files as they are:
--   scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql
--   scripts/sql/2026-12-24_hide_cooling_arm_markers.sql
-- and then the lines below without their dashes. The REVOKE takes the grants on single columns away; the GRANT gives the whole table back.
-- DROP TABLE takes every grant on look_back_open with it, Orion's read too.
-- services/orion-durable-runs/tests/test_look_back_marks_postgres.py runs all of it and compares every view, comment and grant.
--undo BEGIN;
--undo DROP VIEW IF EXISTS orion_scope.curiosity_run_outcomes;
--undo REVOKE SELECT ON public.curiosity_run_outcomes FROM orion_readonly;
--undo GRANT SELECT ON public.curiosity_run_outcomes TO orion_readonly;
--undo DROP VIEW IF EXISTS orion_scope.act_downstream_use;
--undo REVOKE SELECT ON public.act_downstream_use FROM orion_readonly;
--undo GRANT SELECT ON public.act_downstream_use TO orion_readonly;
--undo DROP TABLE IF EXISTS public.look_back_open;
--undo COMMIT;
