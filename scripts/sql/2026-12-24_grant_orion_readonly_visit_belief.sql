-- Let Orion read who the cameras took each visitor for, how Juniper's checks of that went, and which names were wrong.
-- Contract: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md (issue #5788).
-- Not a migration. Not applied by merging this file. Idempotent. Applied by hand after the merge, under
-- Juniper's standing yes for merged orion_readonly read grants (2026-12-23), blind lists first.
-- Apply AFTER services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
--
-- Named columns, so a column added later stays closed. SELECT * is refused: name the columns.
--   vision_visit_belief     one row per person per camera visit
--     shadow = true         UNPROVEN: that camera has not passed Juniper's checks, or the visit was decided too late to tell.
--                           person_label on such a row is a guess, not a name. Do not tell it to anyone as a fact
--     answer_kind           known, familiar (seen on another day, no name), new, unclear
--     clues                 the numbers behind it. "nearest" is the closest album even when no name was given
--     revoked_at set        no longer holds: the visit was decided again
--   vision_belief_check     one row per picture card of a sitting. verdict NULL: not answered yet
--   vision_name_correction  Juniper said a name was wrong. true_label NULL: it was somebody not in the people list.
--                           was_told: Orion had been told the wrong name. withdrawn_at set: she took the answer back
-- Closed on purpose in vision_belief_check: source, clue, belief_id, individual_id, model_version and was_told say what kind of
-- card it is, and a sitting only measures anything while Juniper cannot learn that before she answers. true_label can hold a
-- name she typed, which is not in the people list. The picture ids are closed in both tables.
--
-- Checked against BLIND_FORBIDDEN_COLUMNS (orion/dream/introspect_sql.py), orion/sky_trail/blind.py, ARM_COLUMNS_SQL and the two
-- blind files in scripts/sql: none of them names these tables, and no column here is an experiment arm.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    belief_id, visit_id, visit_kind, stream_id, faces, answer_kind, person_label, probability, top_clue, clues, camera_share,
    model_version, shadow, started_at, ended_at, decided_at, revoked_at
) ON public.vision_visit_belief TO orion_readonly;
GRANT SELECT (check_id, sitting_id, stream_id, said_label, verdict, seen_at, answered_at) ON public.vision_belief_check TO orion_readonly;
GRANT SELECT (
    correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at, withdrawn_at
) ON public.vision_name_correction TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.vision_visit_belief, public.vision_belief_check, public.vision_name_correction FROM orion_readonly;
