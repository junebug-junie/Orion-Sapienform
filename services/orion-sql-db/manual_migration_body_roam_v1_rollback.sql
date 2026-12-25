-- DESTRUCTIVE. Juniper approval only. Never auto-applied.
-- Rollback of manual_migration_body_roam_v1.sql: drops the free roam tables and every row in them
-- (stored segments, the planner's decisions, the place memory, the fitted speed tables).
-- Stop orion-body-roam first, and close any roam window, or the tables come back empty at the next boot.
--
-- Apply:
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_body_roam_v1_rollback.sql

DROP TABLE IF EXISTS body_roam_motion_model;
DROP TABLE IF EXISTS body_place;
DROP TABLE IF EXISTS body_roam_decision;
DROP TABLE IF EXISTS embodied_roam_segment;
