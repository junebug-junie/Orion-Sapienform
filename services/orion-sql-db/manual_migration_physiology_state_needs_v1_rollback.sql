-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_physiology_state_needs_v1.sql
-- DESTRUCTIVE
-- Drops the stored need vectors. Apply by hand only, after durable-runs runs with ORION_PHYSIOLOGY_NEEDS_ENABLED=false
-- and sql-writer runs code without the needs column.
ALTER TABLE physiology_state DROP COLUMN IF EXISTS needs;
