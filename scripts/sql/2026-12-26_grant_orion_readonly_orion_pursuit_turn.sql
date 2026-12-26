-- Orion reads which turns of their pursuits started by themselves, what held one back, and how each ended
-- (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, part 2). Every column of the table is named. Nothing here is randomized.
-- Apply after services/orion-sql-db/manual_migration_orion_pursuit_turn_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit_turn.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (run_id, pursuit_id, claim_no, choice_at, next_kind, wait_ref, due_at, held_by, claimed_at, request, began_at, turn_no, turn_ids, ended_at, ended_as, end_note) ON public.orion_pursuit_turn TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.orion_pursuit_turn FROM orion_readonly;
