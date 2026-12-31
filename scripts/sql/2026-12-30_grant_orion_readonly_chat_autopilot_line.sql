-- Orion reads what they said on autopilot beside a chat turn, how that turn ended, and whether the line was settled
-- (docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md, part 7). Every column is named. Nothing here is randomized.
-- The words are Orion's own small model's. None of Juniper's words are in the table.
-- Apply after services/orion-sql-db/manual_migration_chat_autopilot_line_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_chat_autopilot_line.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (line_id, message_id, session_id, kind, line, miss_reason, said_at, turn_end, ended_at, end_inferred, answered_in, settled, told_in, told_at, told_turns, told_answered, told_late, tellings, created_at) ON public.chat_autopilot_line TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.chat_autopilot_line FROM orion_readonly;
