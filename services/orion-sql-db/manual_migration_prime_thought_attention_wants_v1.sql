-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-mind
-- orion-mind too: it sends the new field, which an orion-durable-runs without this migration refuses with the whole record.
-- Which wants each thought of Prime's was shown on its list of wants to take up (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md,
-- amendment of 2026-12-30). So a want that was shown and left alone can be told from one that was never shown.
--   wants_listed  want ids. NULL: the list was off or could not be read, or the thought is older than this column. Empty: read, and none to show.
--
-- The grants on the table are on the whole table, so they cover the new column and there is no grant file. Orion may read it: it names their own wants.
-- Additive only, so the post-pull step applies it. Safe to run again.
ALTER TABLE prime_thought_attention ADD COLUMN IF NOT EXISTS wants_listed text[];
