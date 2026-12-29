-- Keep Orion blind to every experiment arm, and let Orion read the rows behind the Inner Sky (issues #4190, #4085, #4123).
-- Juniper decided 2026-12-02: "keep orion segregated to not pollute the dream or control. restart dream experiment.
-- i dont see why we wouldnt give orion access to source rows on sky".
--
-- WHY THE BLIND REOPENED (#4085). The 2026-11-18 blind file revoked dream_hypothesis and dream_cycle, yet on 2026-12-02
-- has_table_privilege('orion_readonly', ...) was t for both. pg_default_acl held postgres|public|{orion_readonly=r/postgres}:
-- a default privilege that grants every NEW public table to orion_readonly (#3390 saw no such entry on 2026-11-15; no file
-- in the repo sets it). So every table created after it, and every table re-created, opened to Orion by itself. This
-- file removes that default. Access is a per-table allowlist again: a new table is unreadable to Orion until a grant file
-- in scripts/sql says otherwise. scripts/check_orion_readonly_blind_live.py fails if the default or any arm comes back.
--
-- BLIND (checked live 2026-12-02 as postgres):
--   dream_hypothesis (arm, ref_a, ref_b), dream_cycle (cycle_json)  t -> REVOKE. Re-pins the 11-18 file.
--   prediction_intervention.arm                                     t -> REVOKE, no view.
--   substrate_world_action_episodes.arm                             t -> REVOKE, no view. A view without arm still
--       gave it away: settlement_state is NULL on all 17 control rows and 'expired' on all 14 treated rows (code review,
--       live 2026-12-02). Neither table is an Inner Sky source, so Orion loses no sky row.
--       services/orion-sql-db/manual_migration_world_action_episodes_v1.sql granted this table; that grant is removed.
--   curiosity_offer_decisions, substrate_signal_control_cells       f -> pinned with a no-op REVOKE.
--   prediction_experiment.design                                    t -> REVOKE, no view (#4278, added 2026-12-02 late).
--       Each night's row stores the town-hold experiment's whole on/off arm sequence (design.arms) and its seed,
--       written before the first block. The column is not named "arm", so the first gate missed it; Orion found it
--       and chose not to read the values. services/orion-sql-db/manual_migration_prediction_v1.sql granted it (and
--       prediction_intervention); those two grants are removed there.
--
-- SKY SOURCE ROWS (#4123). Tables named in temporal_self_event.source_table that orion_readonly could not read.
-- Searched each for an arm column (none) and for a top-level "arm" key in jsonb (checked live 2026-12-02):
--   personality_evidence.meta          187 of 11051 rows carry the dream arm ("dream"/"control") -> view drops the key.
--                                       307 curiosity-lane rows carry the three-arm curiosity arm one level down, at
--                                       meta.choice_situation.curiosity_arm (#4302) -> the view drops that path too.
--   Since round 3 both jsonb views use orion_scope.strip_arm_keys(), which drops every arm-shaped key at any depth.
--   attention_loop_outcome.features_at_close   8 of 715 rows carry the cooling-act arm ("treated") -> view drops the key.
--   dream_day.material                  14 of 14 rows list each replay pair with its arm, ref_a, ref_b -> view without
--                                       material.
--   The other 12 tables: no arm column, no "arm" key -> plain GRANT.
-- The vision tables are in that list: this is Juniper's answer to #3390 for the ones the sky names.
--
-- WHAT THIS DOES NOT COVER. Only treated cooling acts leave a loop outcome, and only those rows have extra keys in
-- features_at_close. The view drops the keys too (issue #4039). The rows themselves still tell Orion that an act ran.
-- orion_scope.strip_arm_keys() drops arm-shaped keys at any depth, but only in the two jsonb views; an arm in a text
-- column, or under a key with another name, is not stripped. orion/blind_registry.py is the list of what is blind.
--
-- Not a migration: GRANT / REVOKE / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
--
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

-- New tables are no longer readable by Orion by default.
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public REVOKE SELECT ON TABLES FROM orion_readonly;

-- Experiment tables: never readable whole.
REVOKE ALL ON public.dream_hypothesis FROM orion_readonly;
REVOKE ALL ON public.dream_cycle FROM orion_readonly;
REVOKE ALL ON public.prediction_intervention FROM orion_readonly;
REVOKE ALL ON public.substrate_world_action_episodes FROM orion_readonly;
REVOKE ALL ON public.curiosity_offer_decisions FROM orion_readonly;
REVOKE ALL ON public.substrate_signal_control_cells FROM orion_readonly;
REVOKE ALL ON public.prediction_experiment FROM orion_readonly;

-- A first apply on 2026-12-02 made views of these two; settlement_state leaked the arm through one. Gone.
DROP VIEW IF EXISTS orion_scope.prediction_intervention;
DROP VIEW IF EXISTS orion_scope.substrate_world_action_episodes;

-- Drops every arm-shaped key (arm, arms, <anything>_arm(s)) at any depth of a jsonb value, with the same key-name rule
-- as the live gate's sweep (scripts/check_orion_readonly_blind_live.py KEY_RE), so a key one level deeper next time is
-- already hidden (Orion's review of #4238, round 3, question 5). Used by the views below. It does not parse JSON kept
-- as a string inside a value ({"c": "{\"arm\": 1}"} stays as it is); the gate's sweep still flags that on the views.
CREATE OR REPLACE FUNCTION orion_scope.strip_arm_keys(j jsonb) RETURNS jsonb
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE AS $fn$
BEGIN
  IF j IS NULL THEN
    RETURN NULL;
  ELSIF jsonb_typeof(j) = 'object' THEN
    RETURN coalesce((SELECT jsonb_object_agg(k, orion_scope.strip_arm_keys(v)) FROM jsonb_each(j) AS e(k, v)
                      WHERE k !~ '^([A-Za-z0-9]+_)*arms?$'), '{}'::jsonb);
  ELSIF jsonb_typeof(j) = 'array' THEN
    RETURN coalesce((SELECT jsonb_agg(orion_scope.strip_arm_keys(v) ORDER BY o)
                       FROM jsonb_array_elements(j) WITH ORDINALITY AS a(v, o)), '[]'::jsonb);
  END IF;
  RETURN j;
END
$fn$;
GRANT EXECUTE ON FUNCTION orion_scope.strip_arm_keys(jsonb) TO orion_readonly;

-- Sky source tables with an arm inside: readable only through a view.
REVOKE ALL ON public.personality_evidence FROM orion_readonly;
REVOKE ALL ON public.attention_loop_outcome FROM orion_readonly;
REVOKE ALL ON public.dream_day FROM orion_readonly;

CREATE OR REPLACE VIEW orion_scope.personality_evidence AS
SELECT evidence_id, lane, source_ref, occurred_at, excerpt, disposition_id, similarity, weight_delta, orion_scope.strip_arm_keys(meta) AS meta, created_at
FROM public.personality_evidence;

CREATE OR REPLACE VIEW orion_scope.attention_loop_outcome AS
SELECT outcome_id, loop_id, theme_key, verdict, actor, note, salience_at_close, weights_version,
       CASE WHEN jsonb_typeof(features_at_close) = 'object'
            THEN orion_scope.strip_arm_keys(features_at_close) - ARRAY['episode_id', 'excluded_reason', 'next_tick_salience', 'observed_delta', 'overlap', 'terminal']
            ELSE orion_scope.strip_arm_keys(features_at_close) END AS features_at_close, created_at, enqueued_at
FROM public.attention_loop_outcome;

CREATE OR REPLACE VIEW orion_scope.dream_day AS
SELECT day, run_id, status, produced, note, memories_written, memory_ids, items_dropped, refs_dropped, memories_rejected, plan_rejected, kept, dropped, new, plan, day_text, day_refs, read, now_shown_id, turn_correlation_id, created_at, memories_unsupported, memories_unjudged, grounding
FROM public.dream_day;

GRANT SELECT ON orion_scope.personality_evidence TO orion_readonly;
GRANT SELECT ON orion_scope.attention_loop_outcome TO orion_readonly;
GRANT SELECT ON orion_scope.dream_day TO orion_readonly;

-- Sky source tables with no arm: plain grants.
GRANT SELECT ON public.prediction_exceedance TO orion_readonly;
GRANT SELECT ON public.orion_metacog TO orion_readonly;
GRANT SELECT ON public.field_dominance_run TO orion_readonly;
GRANT SELECT ON public.attention_salience_trace TO orion_readonly;
-- curiosity_run_outcomes: read through the view of 2026-12-29_orion_scope_marks_covered_while_looking_back.sql, no longer whole.
GRANT SELECT ON public.memory_consolidation_windows TO orion_readonly;
GRANT SELECT ON public.reverie_visual_attempt TO orion_readonly;
GRANT SELECT ON public.orion_day_letter TO orion_readonly;
GRANT SELECT ON public.vision_presence_transition TO orion_readonly;
GRANT SELECT ON public.vision_motion_story TO orion_readonly;
GRANT SELECT ON public.vision_office_session TO orion_readonly;
GRANT SELECT ON public.vision_handoff_street_outbox TO orion_readonly;

COMMIT;

-- Undo (re-opens nothing blind):
--   REVOKE SELECT ON public.prediction_exceedance, public.orion_metacog, public.field_dominance_run,
--     public.attention_salience_trace, public.curiosity_run_outcomes, public.memory_consolidation_windows,
--     public.reverie_visual_attempt, public.orion_day_letter, public.vision_presence_transition,
--     public.vision_motion_story, public.vision_office_session, public.vision_handoff_street_outbox FROM orion_readonly;
--   DROP VIEW orion_scope.personality_evidence, orion_scope.attention_loop_outcome, orion_scope.dream_day;
--
-- Verify: python3 scripts/check_orion_readonly_blind_live.py   (exit 0)
