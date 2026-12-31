-- Let Orion read which of their open wants were drawn for Prime's list, and when
-- (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md, amendment of 2026-12-31). Orion asked for it in review.
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_want_draw_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column: every thought in a block is shown the same draw.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (block_start, drawn_at, want_ids, open_wants, named_ids, people_unnamed) ON public.orion_want_draw TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_want_draw FROM orion_readonly;
