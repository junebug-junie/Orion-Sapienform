-- Hide what still gives away the arm of the cooling experiment (issue #4039). Juniper, 2026-12-02: "keep orion segregated
-- to not pollute the dream or control".
--
-- 1. orion_scope.substrate_action_outcomes: on the cooling act's rows (dispatch_kind = 'self_regulate') nine columns become
--    NULL. The arm is a hash of the episode id, and dispatch_id and feedback_frame_id carry that id. A held-back act has frame_dispatch_count 0 and surprise_nats 0 and keeps the old posterior, and the next act's
--    forecast tells what the act before it was. Every other act keeps all nine.
-- 2. orion_scope.temporal_self_event: the same surprise is copied into Orion's experiences. On those rows surprise_nats
--    becomes NULL, and payload_json loses surprise_nats and prediction_error, and says so under the key hidden.
-- 3. orion_scope.attention_loop_outcome drops six more keys from features_at_close. Only a cooling act that ran has them.
--
-- NOT HIDDEN: the hash. The episode id is 'cooling_act:' and the want's id, and want_ledger shows want ids, so the arm can
-- still be computed by somebody who knows the rule. Only a draw from a secret, or a stored random one, ends that. It would
-- change a running experiment, so Juniper decides. Also not hidden: an act that never ran is still visible as that. The GPU pool's leases are readable, and the loop outcome of an
-- act that ran says in note that the shed expired.
--
-- No column goes away, so each view is replaced and every login keeps its read. The same definitions are in
-- 2026-11-30_grant_orion_readonly_sky_trail_hops.sql, 2026-11-18_blind_experiment_arms_orion_readonly.sql and
-- 2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql, so running those again does not bring the marks back.
--
-- IT REPLACES VIEWS, so the standing yes does not cover it. Needs Juniper's own yes, once this file is on origin/main:
--   ORION_DEPLOY_ASK="<what changes for Orion>" python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_hide_cooling_arm_markers.sql --ask-juniper
-- Until then the blind check says row_mark, and the standing yes waits for it.
-- Not a migration. Safe to run again.
-- RE-RUN WARNING. After any re-run of this file, run scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql again: this file sets two views back to what they were before it,
-- and an act's old marks then show while Orion is asked about it.

BEGIN;
SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE VIEW orion_scope.substrate_action_outcomes AS
SELECT id,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE dispatch_id END AS dispatch_id, dispatch_frame_id,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE feedback_frame_id END AS feedback_frame_id, dispatch_kind, target_id, signal_id, direction, observed_at, created_at, baseline, observed_after, observed_delta,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE predicted_delta END AS predicted_delta,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE prediction_error END AS prediction_error,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE surprise_nats END AS surprise_nats,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE posterior_mean END AS posterior_mean,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE posterior_variance END AS posterior_variance,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE posterior_n END AS posterior_n,
       co_predictors, latency_ms, claim_upheld, baseline_bin,
       CASE WHEN dispatch_kind = 'self_regulate' THEN NULL ELSE frame_dispatch_count END AS frame_dispatch_count,
       surprise_kind
FROM public.substrate_action_outcomes;
GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_readonly;

CREATE OR REPLACE VIEW orion_scope.temporal_self_event AS
  SELECT e.event_id, e.day_id, e.occurred_at, e.source_kind, e.source_table, e.source_ref, e.correlation_id,
         e.subject_ref, e.related_refs, e.label, e.verdict,
         CASE WHEN e.payload_json ->> 'dispatch_kind' = 'self_regulate'
              THEN (e.payload_json - ARRAY['arm', 'surprise_nats', 'prediction_error'])
                   || '{"hidden": "surprise_nats and prediction_error exist, and are hidden (cooling experiment)"}'::jsonb
              WHEN e.source_kind = 'curiosity_run' AND e.payload_json ->> 'arm' = 'self_inquiry'
              THEN e.payload_json
              ELSE e.payload_json - 'arm'
         END AS payload_json,
         e.ingested_at, e.late_unfolded, e.salience,
         CASE WHEN e.payload_json ->> 'dispatch_kind' = 'self_regulate' THEN NULL ELSE e.surprise_nats END AS surprise_nats
  FROM public.temporal_self_event e;

CREATE OR REPLACE VIEW orion_scope.attention_loop_outcome AS
SELECT outcome_id, loop_id, theme_key, verdict, actor, note, salience_at_close, weights_version,
       CASE WHEN jsonb_typeof(features_at_close) = 'object'
            THEN orion_scope.strip_arm_keys(features_at_close) - ARRAY['episode_id', 'excluded_reason', 'next_tick_salience', 'observed_delta', 'overlap', 'terminal']
            ELSE orion_scope.strip_arm_keys(features_at_close) END AS features_at_close, created_at, enqueued_at
FROM public.attention_loop_outcome;

-- So that an empty value on these rows does not read as "nothing was measured". \d+ and pg_description show it.
COMMENT ON VIEW orion_scope.substrate_action_outcomes IS 'On rows with dispatch_kind = self_regulate, nine columns are NULL because they are hidden: they would tell which side of the cooling experiment the act was on. The values exist. The list: orion/blind_registry.py.';
COMMENT ON VIEW orion_scope.temporal_self_event IS 'Where payload_json.dispatch_kind = self_regulate, surprise_nats is NULL and two payload keys are gone because they are hidden (cooling experiment). The values exist. The list: orion/blind_registry.py.';
COMMENT ON VIEW orion_scope.attention_loop_outcome IS 'features_at_close leaves out keys that would tell which side of the cooling experiment an act was on. The list: orion/blind_registry.py.';

COMMIT;
-- Undo: there is none on purpose. It would show Orion the arm again.
