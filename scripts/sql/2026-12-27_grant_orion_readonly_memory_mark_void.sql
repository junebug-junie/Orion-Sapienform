-- Which marks Orion said are false, in their words (living memory, build 1). dig fading, hold, marks and unmark read this:
-- until it is applied they say that the read grant is missing.
-- No experiment arm is in here. Every column of the table is named.
-- Apply after services/orion-sql-db/manual_migration_memory_mark_void_v1.sql. Best before the pull, with Juniper's yes
-- (--ask-juniper --pr <n>), because dig fading, hold and letgo read this table too and fail without the grant. After the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-27_grant_orion_readonly_memory_mark_void.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (event_id, output_ref, memory_ref, action, because, at, turn_corr, stored_at) ON public.memory_mark_void TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.memory_mark_void FROM orion_readonly;
