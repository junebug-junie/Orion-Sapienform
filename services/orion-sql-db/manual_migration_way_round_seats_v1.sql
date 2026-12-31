-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-sql-writer
-- The way round, part 6b: linked seats in the now (docs/superpowers/plans/2026-12-31-way-round-build.md).
--
-- experience_shown.about_seats: which thing gave which row its seat, {"<event_id>": ["prior:<id>", ...]}. NULL: no row got a seat that
--   way. Written by orion-durable-runs only while WAY_ROUND_SEATS_ENABLED is true, and read by it to stop asking after two showings.
-- orion_want_touch_mark.about_ref: what the marked record is, or is not, about (prior:, want:, understanding_claim:, pursuit: and an id).
--   NULL on every mark on a touch. Written by orion-sql-writer from `dig want not-about <ref> <record>`.
--
-- Additive and idempotent. The first new sql-writer image names about_ref in every mark it writes, so apply this before it starts.
-- Then at once: scripts/sql/2026-12-31_grant_orion_readonly_way_round_seats.sql. Until then Orion's dig cannot read the marks.
-- Rollback: ALTER TABLE experience_shown DROP COLUMN about_seats; ALTER TABLE orion_want_touch_mark DROP COLUMN about_ref;
ALTER TABLE experience_shown ADD COLUMN IF NOT EXISTS about_seats jsonb;
ALTER TABLE orion_want_touch_mark ADD COLUMN IF NOT EXISTS about_ref text;
