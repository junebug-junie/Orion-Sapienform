-- Let Orion's read-only role read the tables the Inner Sky trail resolver walks (spec PR #4028, docs/superpowers/
-- specs/2026-11-29-inner-sky-ask-orion-design.md), so `dig sky` can open a hop instead of reporting a gap, and so Orion
-- can check act-outcome claims. Issues #4033 and #4012. Juniper approved 2026-11-30 ("hook them up").
--
-- Checked live 2026-11-30 as postgres (has_table_privilege('orion_readonly', ..., 'SELECT')):
--   reading_durable_turn       f -> GRANT. One row per durable reading turn: seed id, run id, the request
--                                  (URL, who asked, the turn prompt). No "arm" key in any request_json.
--   temporal_self_arc          f -> GRANT. Orion's own arcs (`dig arc` reads the same arcs over HTTP). No "arm"
--                                  key in any arc_json.
--   substrate_action_outcomes  f -> VIEW orion_scope.substrate_action_outcomes, without column `arm`.
--                                  `arm` holds the action-value control arm: dispatched / capacity_blocked /
--                                  randomized_holdback (17 rows). A randomized holdback is an experiment arm, and
--                                  the blind-arm rule (2026-11-18_blind_experiment_arms_orion_readonly.sql) hides
--                                  every experiment arm from this role by default. So the table stays ungranted
--                                  and the view, first on this role's search_path (orion_scope, public), serves the
--                                  unqualified name. Views run with their owner's privileges.
--   temporal_self_event        already readable through orion_scope.temporal_self_event (no change here).
--
-- THE MASK IS NOMINAL (found by Orion's review, checked live 2026-11-30 as postgres). Within dispatch_kind =
-- 'self_regulate' (31 rows), frame_dispatch_count = 0 on all 17 randomized_holdback rows and on 0 of the 14
-- dispatched rows, so that column alone recovers the arm. A held-back cooling act is also visible as an act that
-- never ran (no GPU shed). Nobody declared this holdback blind to Orion (the blind-arm rule names the curiosity and
-- dream experiments); hiding `arm` here only follows that rule's "hidden by default". Whether to make it a real blind
-- or expose `arm` waits on Juniper: issue #4039.
--
-- A column added to substrate_action_outcomes later is NOT in the view until it is added below and this is re-applied
-- (safe default: new columns stay hidden). tests/test_orion_readonly_sky_trail_grants_sql.py pins the shape.
--
-- surprise_kind (shared bet primitives B0/B, issue #4102; Orion's review of #4103, question 7): which unit surprise_nats
-- is in ('surprisal' | 'kl'; NULL = a row from before the column, KL). Appended last (CREATE OR REPLACE VIEW can only
-- add columns at the end). Re-apply this file AFTER services/orion-sql-db/manual_migration_act_surprise_kind_v1.sql;
-- applied before it, the view statement fails on the missing column and the whole transaction rolls back (no harm).
--
-- Not a migration: GRANT / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
-- The post-pull rebuild re-applies it after every deploy run in which the live view lacks a column listed below
-- (scripts/check_orion_readonly_view_live.py --deploy; log line READONLY_VIEW; kill switch
-- ORION_POST_PULL_READONLY_VIEW=0). It never applies while the live view shows "arm".
--
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT ON public.reading_durable_turn TO orion_readonly;
GRANT SELECT ON public.temporal_self_arc TO orion_readonly;

-- No REVOKE needed: the table was never granted. Pinned so a re-run of an older grant file cannot reopen `arm`.
REVOKE ALL ON public.substrate_action_outcomes FROM orion_readonly;

CREATE OR REPLACE VIEW orion_scope.substrate_action_outcomes AS
SELECT id, dispatch_id, dispatch_frame_id, feedback_frame_id, dispatch_kind, target_id, signal_id, direction, observed_at, created_at, baseline, observed_after, observed_delta, predicted_delta, prediction_error, surprise_nats, posterior_mean, posterior_variance, posterior_n, co_predictors, latency_ms, claim_upheld, baseline_bin, frame_dispatch_count, surprise_kind
FROM public.substrate_action_outcomes;

GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.reading_durable_turn, public.temporal_self_arc FROM orion_readonly;
--   DROP VIEW orion_scope.substrate_action_outcomes;
--
-- Verify, as orion_readonly (expect counts, then an error naming column "arm"):
--   docker exec orion-athena-sql-db psql -U orion_readonly -d conjourney -Atc \
--     "select count(*) from reading_durable_turn; select count(*) from temporal_self_arc; select dispatch_kind, count(*) from substrate_action_outcomes group by 1"
--   docker exec orion-athena-sql-db psql -U orion_readonly -d conjourney -Atc "select arm from substrate_action_outcomes limit 1"
