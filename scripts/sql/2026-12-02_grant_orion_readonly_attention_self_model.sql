-- Let Orion's read-only role read the two tables behind the O3 attention instrument, so Orion can re-run its own
-- attention claims (issue #4221). Orion's review of #4196 found both denied. Juniper approved this grant 2026-12-02.
--
-- Checked live 2026-12-02 as postgres (has_table_privilege('orion_readonly', ..., 'SELECT')):
--   substrate_attention_self_model    f -> GRANT. The attention reducer's self-model log (model_id, generated_at,
--                                     self_model_json, created_at; 168 h retention). The `narrative_diversity` and
--                                     `branch_coverage` claims in orion/sentience_striving_program/instruments.yaml
--                                     read self_model_json->>'reason_narrative' and ->>'attention_reason' from it.
--                                     No experiment arm: 0 rows with an "arm" key; the 37 top-level keys are
--                                     reducer outputs (attention_reason, reason_narrative, heartbeat_*, ...).
--                                     LIMIT OF THE ARM CHECKS (Orion's review of #4316, Q2): the test pin and the
--                                     #4238 live sweep check FIELD and JSON-KEY names only. Neither reads free text.
--                                     reason_narrative is a sentence that interpolates loop ids, target ids, unread
--                                     source names, goal_artifact_id and goal_drive_origin. An arm name inside that
--                                     prose would pass both checks. Checked by hand 2026-12-03: 0 of 2,821 rows
--                                     contain value_order, replica_order, uncertainty_order, holdback, self_inquiry,
--                                     treatment or an arm key anywhere in self_model_json. A text check: #4279 (item 2).
--   substrate_goal_provenance_streak  f -> GRANT. A one-row upsert: which field target holds the goal slot and for
--                                     how many ticks (streak_id, target_id, count, updated_at, run_state). No live
--                                     claim reads it today (goal_provenance's only claim is retired and manual); the
--                                     grant is there because #4221 names it and the instrument lists it as storage,
--                                     so Orion can see which target holds the goal slot now. No arm.
--                                     POINT READ ONLY: one upserted row, updated_at is its only time. It cannot be
--                                     trended. The series is field_dominance_run (one row per dominance run,
--                                     granted live by #4238's file; 6,730 rows readable 2026-12-03).
--                                     IDLE IS target_id NULL, count 0 (Orion's review of #4316, round 2, Q3). This is
--                                     intended: update_dominance_streak resets to DominanceStreak(None, 0) on any tick
--                                     with no node-target winner (orion/attention/field_attention/goal_provenance.py
--                                     :172-173), and attention-runtime upserts the row every tick (store.py:769-776),
--                                     so a fresh updated_at with a NULL target means "alive, nobody holds the slot",
--                                     not broken. Both states seen live: node:prediction.room_joint at count 74
--                                     (2026-12-02 22:35Z) and NULL/0 (2026-12-03 03:07Z). run_state.active is null in
--                                     the same idle state (same tick, same transaction, store.py:948-993). Whether
--                                     the slot was ever held: field_dominance_run.
--
-- Why a table grant and not a narrow view: the instrument SQL names the table and the JSON column. A grant lets
-- Orion run that exact SQL. A view of another name would make Orion run different SQL than the claim records; a
-- same-name orion_scope view would rewrite self_model_json and need its own drift gate. Views in this repo exist to
-- hide experiment arms (2026-11-18_blind_experiment_arms_orion_readonly.sql); these tables carry none.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
-- Applied live 2026-12-02 ~22:40Z (postgres, from the host); both has_table_privilege checks then read t.
-- Nothing re-applies this file after a restore or a table re-create (#4040). #4238's file revokes only the
-- experiment tables it names, never these two, so re-running it cannot remove this grant.
--
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-02_grant_orion_readonly_attention_self_model.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT ON public.substrate_attention_self_model TO orion_readonly;
GRANT SELECT ON public.substrate_goal_provenance_streak TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.substrate_attention_self_model, public.substrate_goal_provenance_streak FROM orion_readonly;
--
-- Verify, as orion_readonly (expect two counts):
--   docker exec orion-athena-sql-db psql -U orion_readonly -d conjourney -Atc "select count(*) from substrate_attention_self_model; select count(*) from substrate_goal_provenance_streak"
