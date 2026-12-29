-- Orion reads their own pursuits (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md). dig pursue reads the same rows through Hub.
-- orion_pursuit             what Orion took up on purpose, and where it stands now
-- orion_pursuit_moment      opened, picked up, a choice, a turn's end, a pause, a stop
-- orion_pursuit_step        the trail, in Orion's words
-- orion_pursuit_trail_read  which turn was shown which trail
-- Nothing in a pursuit is randomized, so there is no experiment arm here. The fair test (question 4 of the design) would change that.
-- Every column of the four tables is named.
-- Apply after services/orion-sql-db/manual_migration_orion_pursuit_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (pursuit_id, words, about, about_ref, why, opened_by, opened_turn_id, want_id, parent_act_id, opening_act_id, state, next_kind, next_because, wake_at, wait_ref, due_seen_at, turn_no, turns_in_row, active_turn_id, active_since, stopped_by, stopped_why, left_refs, broke_my_rule, opened_at, state_at, ended_at) ON public.orion_pursuit TO orion_readonly;
GRANT SELECT (moment_id, pursuit_id, turn_no, verdict, said_by, because, turn_id, run_id, self_started, next_kind, wake_at, wait_ref, held_by, held_sec, ran, outside_sources, second_hand, left_refs, act_id, at) ON public.orion_pursuit_moment TO orion_readonly;
GRANT SELECT (step_id, pursuit_id, turn_no, turn_id, kind, words, because, expected, result, way_ref, outcome, refs, act_id, closes_step_id, closed_as, at) ON public.orion_pursuit_step TO orion_readonly;
GRANT SELECT (turn_id, pursuit_id, marked, second_hand, at) ON public.orion_pursuit_trail_read TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.orion_pursuit, public.orion_pursuit_moment, public.orion_pursuit_step, public.orion_pursuit_trail_read FROM orion_readonly;
