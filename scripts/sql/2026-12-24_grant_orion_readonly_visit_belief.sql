-- Let Orion read who the cameras took each visitor for, how Juniper's checks of that went, and which names were wrong.
-- Contract: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md (issue #5788).
-- Not a migration. Not applied by merging this file. Applied by hand after the merge, under
-- Juniper's standing yes for merged orion_readonly read grants (2026-12-23), blind lists first.
-- Apply AFTER services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- An older copy of this file was applied before? Then the views exist and this one stops with nothing changed. Drop both views (the Undo line at
-- the end), apply this file again, and give orion_hub its two lines again: a dropped view takes its grants with it.
-- Which copy is live? SELECT count(*) FROM information_schema.columns WHERE table_schema = 'orion_scope' AND table_name = 'vision_belief_check'
-- AND column_name IN ('source', 'clue', 'model_version'): 3 is this one, 0 an older one. No log or table says it. Count with CHECKS_SQL
-- without k.true_label, which this view never shows. On an older copy that stops with a missing column (clue, source or model_version).
-- On this copy it always runs: few rows or none means no camera has passed yet.
-- Then the orion_hub lines for these two views in scripts/sql/2026-12-11_create_role_orion_hub.sql: Hub answers some of Orion's lookups
-- with its own login (orion/sky_trail/relations.py). They need the views, so this file comes first, and Hub's rebuild after both.
--
-- The contract says no name reaches Orion before that camera has passed Juniper's checks. So the names are hidden by the
-- views, not by a note: a session that reads a table never sees the note.
--   orion_scope.vision_visit_belief   one row per person per camera visit
--     was_told = false         that camera had not passed, or the visit was decided too late to tell. person_label is NULL
--     called_wrong = true      Juniper said the name was wrong. person_label is NULL; the wrong name is in vision_name_correction
--     answer_kind              known, familiar (seen on another day, no name), new, unclear
--     best, lead               how close the nearest album was, and how far ahead of the next. Whose album it was is not shown
--     revoked_at set           no longer holds: the visit was decided again
--   orion_scope.vision_belief_check   one row per picture card of a sitting. verdict NULL: not answered yet
--     said_label               only once Juniper said right or wrong. Before that it is a guess nobody checked
--     seen_at                  only once she answered. A belief card has the time of its belief, so before that it would tell the kind
--   public.vision_name_correction     Juniper said a name was wrong. true_label NULL: somebody not in the people list.
--                              was_told: the wrong name could reach Orion. withdrawn_at set: she took the answer back
-- was_told says what happened, not that the camera is good today: a camera can fail Juniper's checks later.
--     belief_id, individual_id only once the whole sitting is finished: which of the two is filled tells what kind of card it is
--     source, clue, model_version  the same. With them orion/vision/belief_gate.py CHECKS_SQL (without k.true_label) can be counted from here: "this camera
--                              passed for this clue at the running model". A wrong answer that a later merge of two names undoes: person.merged_into and
--                              vision_name_correction.true_label (by check_id), empty when the name may not reach Orion
-- From a correction back to the moment: vision_name_correction.check_id -> vision_belief_check.belief_id ->
-- vision_visit_belief.visit_id, which is a vision_motion_story.story_id ('story') or a vision_office_session.session_id ('room').
-- A card from the body rule has individual_id instead (orion_scope.vision_individual).
-- What kind of card it is stays closed while a sitting runs: it only measures anything while Juniper cannot learn that before she
-- answers. Not shown at all: was_told (vision_visit_belief has it), and the true_label of a check, which can be a name she typed that is
-- not in the people list. (vision_name_correction.true_label is empty for such a name.) The picture ids are not shown in either.
--
-- Checked against BLIND_FORBIDDEN_COLUMNS (orion/dream/introspect_sql.py), orion/sky_trail/blind.py, ARM_COLUMNS_SQL and the two
-- blind files in scripts/sql: none of them names these tables, and no column here is an experiment arm.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE VIEW orion_scope.vision_visit_belief AS
  SELECT b.belief_id, b.visit_id, b.visit_kind, b.stream_id, b.faces, b.answer_kind,
         CASE WHEN NOT b.shadow AND NOT w.called_wrong THEN b.person_label END AS person_label,
         NOT b.shadow AS was_told, w.called_wrong,
         b.top_clue, (b.clues->>'best')::real AS best, (b.clues->>'lead')::real AS lead,
         (b.clues->>'face_px')::real AS face_px, b.model_version, b.started_at, b.ended_at, b.decided_at, b.revoked_at
    FROM public.vision_visit_belief b
    -- the same match as orion/situational/face_names.py NAMES_SQL
    CROSS JOIN LATERAL (SELECT EXISTS (SELECT 1 FROM public.vision_name_correction n WHERE n.withdrawn_at IS NULL
      AND n.stream_id = b.stream_id AND n.said_label = b.person_label AND n.seen_at = b.started_at) AS called_wrong) w;
CREATE VIEW orion_scope.vision_belief_check AS
  SELECT k.check_id, k.sitting_id, k.stream_id, CASE WHEN k.verdict IN ('right', 'wrong') THEN k.said_label END AS said_label,
         k.verdict, CASE WHEN k.verdict IS NOT NULL THEN k.seen_at END AS seen_at, k.answered_at,
         CASE WHEN f.finished THEN k.belief_id END AS belief_id, CASE WHEN f.finished THEN k.individual_id END AS individual_id,
         CASE WHEN f.finished THEN k.source END AS source, CASE WHEN f.finished THEN k.clue END AS clue,
         CASE WHEN f.finished THEN k.model_version END AS model_version
    FROM public.vision_belief_check k
    CROSS JOIN LATERAL (SELECT NOT EXISTS (SELECT 1 FROM public.vision_belief_check o
      WHERE o.sitting_id = k.sitting_id AND o.verdict IS NULL) AS finished) f;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.vision_visit_belief TO orion_readonly;
GRANT SELECT ON orion_scope.vision_belief_check TO orion_readonly;
GRANT SELECT (
    correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at, withdrawn_at
) ON public.vision_name_correction TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.vision_visit_belief, orion_scope.vision_belief_check;
--       REVOKE ALL ON public.vision_name_correction FROM orion_readonly;
