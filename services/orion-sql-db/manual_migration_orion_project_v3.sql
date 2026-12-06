-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-durable-runs
-- Swing B slice 2: the step row records which folder the step ran in.
-- Filename sorts after manual_migration_orion_project_v2.sql so the table exists.
-- Additive: one nullable column, no default, no backfill.
--
-- The active-slot CHECK in v2 is NOT VALID. A NULL slot on an active row
-- escapes uq_orion_project_active_slot. sql-writer fills a free slot on merge.
-- After that backfill, validate by hand (not auto-applied; it locks the table):
--   ALTER TABLE orion_project VALIDATE CONSTRAINT orion_project_active_slot_ck;

ALTER TABLE orion_project_step ADD COLUMN IF NOT EXISTS workdir text;
