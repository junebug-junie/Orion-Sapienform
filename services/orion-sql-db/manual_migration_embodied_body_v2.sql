-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs
-- Body car Phase 6 storage (docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md,
-- "Proposed schema / API changes" item 6). Seven nullable columns on embodied_action. Nothing else.
--
--   why               Orion's reason for an Orion move, in Orion's words (1..280 chars). Copied from the request
--                     onto the row. Shown in the Temporal Self label. No code path copies it to an outside system.
--   orion_session_id  the session lease the row belongs to (an Orion move, an RC demonstration, or an attended
--                     nudge made while a session is armed).
--   human_label       moved / not_moved / wheels_up / confounder:<word>. Given by a person at drive time; Orion
--                     never infers one. NULL: no label.
--   label_by          who gave human_label (self-declared, issue #4511).
--   demo_kind         arm_proof / drive on an RC demonstration row; NULL on every other row.
--   applied_trace     RC demonstration: [[t_ms, left, right], ...], what the Uno applied per telemetry line.
--                     A record of the command path, never evidence of motion.
--   trace_truncated   true when the trace hit its cap and was cut.
--
-- Who needs it: orion-sql-writer maps all seven (app/models/embodied_body.py), so every read and write of
-- embodied_action fails without them. orion-durable-runs selects why for the Temporal Self label
-- (app/temporal_self_sources.py).
--
-- Not here, on purpose:
--   * embodied_body_event needs no change: kind is free text (v1 has no CHECK), so a 'session_ended' row
--     stores as is (to_value = ended reason, detail = lease id, who, moves used, moves max).
--   * the view embodied_witness_reason_counts and its orion_readonly grant live in
--     scripts/sql/2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql. A view is a SELECT, and
--     neither SELECT nor GRANT is on the post-pull allowlist; one refused statement would stop this whole
--     file from auto-applying and hold every later migration.
--   * traverse_acts and retry_after_s ride the outcome message only. They are not columns.
--
-- Apply (the post-pull rebuild applies it automatically: ADD COLUMN only, no default, no constraint):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_embodied_body_v2.sql
-- Undo: none needed. The columns are nullable and unread while no session is armed.

ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS why text;
ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS orion_session_id text;
ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS human_label text;
ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS label_by text;
ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS demo_kind text;
ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS applied_trace jsonb;
ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS trace_truncated boolean;
