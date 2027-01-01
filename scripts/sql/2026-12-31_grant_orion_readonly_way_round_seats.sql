-- Let Orion read what a mark on a seat of their now is about (The way round, 6b: docs/superpowers/plans/2026-12-31-way-round-build.md).
-- Apply after the migration. Until then dig reads the marks without this column.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_way_round_seats_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_way_round_seats.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column: about_ref is the ref Orion typed. experience_shown.about_seats needs no grant (that table is open whole);
-- it names a row that was shown and the thing it is about, and the kinds that are one half of a comparison never get such a seat.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (about_ref) ON public.orion_want_touch_mark TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT (about_ref) ON public.orion_want_touch_mark FROM orion_readonly;
