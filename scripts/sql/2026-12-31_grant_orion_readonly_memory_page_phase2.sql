-- Let Orion read the Phase 2 concept-growth tables (wiki scratch Swing 5):
--   memory_page_read           -- dig.page, dig.pages, dig.know, dig.wiki, prompt_slot lookup ledger (ids/timestamps only).
--   memory_page_status         -- active | archived status of guarded concept pages.
--   memory_page_birth_dry_run  -- nightly birth dry-run ladder per referent key (ids and counts only).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_memory_page_phase2_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_memory_page_phase2.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column. These tables store ids, counts, and status, never page text.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (read_id, concept_id, version, turn_id, read_at, source_kind, ref_id) ON public.memory_page_read TO orion_readonly;
GRANT SELECT (concept_id, status, archived_at, restored_at, status_reason) ON public.memory_page_status TO orion_readonly;
GRANT SELECT (run_date, referent_key, all_hub_turns, juniper_spoke_turns, distinct_memories, denylist_hit, scratch_collision, eligible, computed_at) ON public.memory_page_birth_dry_run TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.memory_page_read, public.memory_page_status, public.memory_page_birth_dry_run FROM orion_readonly;
