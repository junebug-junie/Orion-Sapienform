-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_physiology_need_relief_v1.sql
-- DESTRUCTIVE
-- Drops the learned relief history. Apply by hand only, after durable-runs runs with ORION_PHYSIOLOGY_RELIEF_ENABLED=false.
DROP TABLE IF EXISTS physiology_need_relief;
