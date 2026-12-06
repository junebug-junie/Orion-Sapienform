-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Swing B slice 2: one orion_project_step row per carry correlation_id.
-- Filename sorts after manual_migration_orion_project_v3.sql so the table exists.
-- Additive. CONCURRENTLY so a re-run stays on the auto-apply allowlist.
-- Hub's close treats a unique violation on this index as the existing row.
--
-- The active-slot CHECK in v2 is NOT VALID. A NULL slot on an active row
-- escapes uq_orion_project_active_slot. sql-writer fills a free slot on merge.
-- After that backfill, validate by hand (not auto-applied; it locks the table):
--   ALTER TABLE orion_project VALIDATE CONSTRAINT orion_project_active_slot_ck;

CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_orion_project_step_correlation
    ON orion_project_step (correlation_id);
