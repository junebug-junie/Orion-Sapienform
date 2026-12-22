-- Hide curiosity-replica plan acts, and the holdback arm on the rows that remain, from Orion's
-- read role (issue #4858). Juniper took the filtered view and the revoke on 2026-12-11.
--
-- A plan row (actor curiosity.replica, object_ref curiosity_replica_plan:<id>) exists only for a run
-- that drew the replica arm of the three-arm curiosity test (PR #3183). The 2026-12-06 rhythm grant
-- gave orion_readonly SELECT on public.grammar_acts, so that role could read the plan and the arm.
-- orion_readonly's search_path is orion_scope, public, so this view shadows the table for an
-- unqualified read. The view runs as its owner, so the role needs no grant on the table.
--
-- What the view does:
--   * Drops rows whose object_ref starts with curiosity_replica_plan:. A null object_ref stays.
--   * On curiosity.replica and curiosity.replica.answer, test_before that starts with holdback: becomes
--     null. Other actors keep test_before (promise refs, visual_dispatch, and the rest).
--   * On those two actors, a note ending in " (treated)" or " (control)", with an optional ", delivered"
--     inside the parentheses, loses that suffix. If treated, control, holdback, replica_order, or
--     "arm=" / "arm:" would still be in the note, the note becomes null. Other actors keep outcome_note.
--     The same words are the drift guard in orion/temporal_self/sources.py (_REPLY_ARM, _ARM_LEFT).
--
-- Columns. Dig organs (orion/dig/organs.py) selects actor, verb, opened_at, closed_at, act_id,
-- outcome_note. Its eval selects act_id. The replica rhythm clock filters on actor and reads closed_at
-- (config/rhythm/clocks.yaml, orion-mind.curiosity_replica_tick). The measure pass itself still reads
-- public.grammar_acts as the postgres writer. This view lists every column grammar_acts has today so
-- that audit can see the rest of the row. A column added later is not here until this file lists it.
--
-- Column order follows GrammarActSQL, not the live table. surprise_kind was added later, so on
-- public.grammar_acts it is the last column (ordinal 34, read 2026-12-11). In this list it sits
-- where the model puts it. Readers name columns. Nothing that reads as orion_readonly takes a
-- grammar_acts column by position. SELECT * through this view is not the same order as SELECT *
-- on the raw table.
--
-- Who is shadowed. Only orion_readonly has search_path orion_scope, public. The postgres role has
-- no search_path setting, so an unqualified grammar_acts is public.grammar_acts. The self-monitor
-- collect and gate, the output-used and act-cost reads, the promise view, and the grammar evals
-- connect with POSTGRES_URI as the postgres user. They do not SET ROLE orion_readonly. Dig organs
-- do read through this view, on purpose.
--
-- Arm words that remain. On the 39 replica rows that are not plans (read 2026-12-11), this view's
-- test_before and outcome_note projections leave no arm word. expect_basis on the 19 answer rows
-- is one fixed sentence, the shared grading rule in orion/curiosity/replica/answers.py
-- (ANSWER_BASIS). It names both arms. It does not say which arm that row drew. This view leaves
-- it. object_ref, signal_id, goal_ref, workspace_ref, surprise_kind, verb, and cost_json had no
-- arm word on those 39 rows.
-- After apply, as orion_readonly, this returns 0:
--   SELECT count(*) FROM grammar_acts
--    WHERE actor IN ('curiosity.replica', 'curiosity.replica.answer')
--      AND (coalesce(test_before, '') ~* '\ytreated\y|\ycontrol\y|\yholdback\y|\yreplica_order\y|arm[[:space:]]*[=:]'
--        OR coalesce(outcome_note, '') ~* '\ytreated\y|\ycontrol\y|\yholdback\y|\yreplica_order\y|arm[[:space:]]*[=:]');
--
-- The chronicle (services/orion-durable-runs/app/temporal_self_sources.py, replica_thought) also reads
-- the raw table. The postgres role's search_path is "$user", public, so an unqualified grammar_acts is
-- public.grammar_acts, not this view. That query drops a row whose test_before is holdback:control.
-- This view turns that value into null, and coalesce(null, '') is not holdback:control, so a held-back
-- row would pass. Do not point the chronicle at this view.
--
-- The other grants in scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql stay. Re-running
-- that file, or scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql, grants the raw table
-- again. Re-run this file after either of those.
--
-- Not a migration: GRANT / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent.
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql
--
-- Verify:
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.grammar_acts', 'SELECT');  -- t
--   SELECT has_table_privilege('orion_readonly', 'public.grammar_acts', 'SELECT');       -- f
--   BEGIN; SET LOCAL ROLE orion_readonly; SET LOCAL search_path = orion_scope, public;
--   SELECT count(*) FROM grammar_acts WHERE object_ref LIKE 'curiosity_replica_plan:%';  -- 0
--   ROLLBACK;

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE SCHEMA IF NOT EXISTS orion_scope;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;

-- security_barrier: the row filter runs before a caller's expression, so a cast or a
-- function cannot pull a plan row's note out through an error.
CREATE OR REPLACE VIEW orion_scope.grammar_acts
  WITH (security_barrier = true) AS
SELECT act_id,
       parent_act_id,
       trace_id,
       level,
       actor,
       verb,
       object_ref,
       CASE
         WHEN actor IN ('curiosity.replica', 'curiosity.replica.answer')
          AND test_before LIKE 'holdback:%' THEN NULL
         ELSE test_before
       END AS test_before,
       signal_id,
       direction,
       horizon_sec,
       expect_basis,
       predicted,
       predicted_n,
       cold_start,
       goal_ref,
       workspace_ref,
       session_id,
       correlation_id,
       opened_at,
       horizon_at,
       open_event_id,
       cost_json,
       outcome_value,
       outcome_source,
       CASE
         WHEN actor NOT IN ('curiosity.replica', 'curiosity.replica.answer') THEN outcome_note
         WHEN regexp_replace(coalesce(outcome_note, ''), ' \((treated|control)(, delivered)?\)$', '')
              ~* '\ytreated\y|\ycontrol\y|\yholdback\y|\yreplica_order\y|\yarm[[:space:]]*[=:]'
         THEN NULL
         ELSE regexp_replace(outcome_note, ' \((treated|control)(, delivered)?\)$', '')
       END AS outcome_note,
       error,
       surprise_nats,
       surprise_kind,
       outcome_row_id,
       closed_at,
       close_event_id,
       created_at,
       updated_at
  FROM public.grammar_acts
 WHERE coalesce(object_ref, '') NOT LIKE 'curiosity_replica_plan:%';

REVOKE SELECT ON public.grammar_acts FROM orion_readonly;

GRANT SELECT ON orion_scope.grammar_acts TO orion_readonly;

COMMIT;

-- Undo (this gives the raw table back, plans and arm included):
--   REVOKE SELECT ON orion_scope.grammar_acts FROM orion_readonly;
--   DROP VIEW IF EXISTS orion_scope.grammar_acts;
--   GRANT SELECT ON public.grammar_acts TO orion_readonly;
