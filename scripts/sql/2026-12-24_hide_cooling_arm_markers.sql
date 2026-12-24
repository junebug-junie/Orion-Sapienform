-- Hide what still gives away the arm of the cooling experiment (issue #4039). Juniper, 2026-12-02: "keep orion segregated
-- to not pollute the dream or control".
--
-- 1. orion_scope.substrate_action_outcomes loses frame_dispatch_count. It is 0 on every held-back cooling act and on no
--    cooling act that ran, so it alone told the arm. CREATE OR REPLACE VIEW cannot drop a column, so the view is dropped
--    and made again, with the same other columns in the same order.
-- 2. orion_scope.attention_loop_outcome drops five more keys from features_at_close. Only the 8 rows of a cooling act
--    that ran have them (read 2026-12-24). The column stays, with every other key.
--
-- NOT HIDDEN: an act that never ran is still visible as that, and those 8 rows still say in note that the shed expired.
-- Orion loses frame_dispatch_count on every other act too. It counts how many acts one frame sent.
--
-- Both logins that read these views today get their read back: orion_readonly, and orion_hub (Hub's own login).
-- The same two definitions are in 2026-11-30_grant_orion_readonly_sky_trail_hops.sql and
-- 2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql, so running those again does not bring the marks back.
--
-- IT REPLACES VIEWS, so the standing yes does not cover it. Needs Juniper's own yes, once this file is on origin/main:
--   ORION_DEPLOY_ASK="<what changes for Orion>" python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_hide_cooling_arm_markers.sql --ask-juniper
-- Until then the blind check says arm_column, and no other read grant can be applied.
-- Not a migration. Safe to run again.
BEGIN;
SET LOCAL lock_timeout = '10s';

DROP VIEW IF EXISTS orion_scope.substrate_action_outcomes;
CREATE OR REPLACE VIEW orion_scope.substrate_action_outcomes AS
SELECT id, dispatch_id, dispatch_frame_id, feedback_frame_id, dispatch_kind, target_id, signal_id, direction, observed_at, created_at, baseline, observed_after, observed_delta, predicted_delta, prediction_error, surprise_nats, posterior_mean, posterior_variance, posterior_n, co_predictors, latency_ms, claim_upheld, baseline_bin, surprise_kind
FROM public.substrate_action_outcomes;
GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_readonly;
GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_hub;

CREATE OR REPLACE VIEW orion_scope.attention_loop_outcome AS
SELECT outcome_id, loop_id, theme_key, verdict, actor, note, salience_at_close, weights_version,
       CASE WHEN jsonb_typeof(features_at_close) = 'object'
            THEN orion_scope.strip_arm_keys(features_at_close) - ARRAY['episode_id', 'next_tick_salience', 'observed_delta', 'overlap', 'terminal']
            ELSE orion_scope.strip_arm_keys(features_at_close) END AS features_at_close, created_at, enqueued_at
FROM public.attention_loop_outcome;

COMMIT;
-- Undo: there is none on purpose. It would show Orion the arm again.
