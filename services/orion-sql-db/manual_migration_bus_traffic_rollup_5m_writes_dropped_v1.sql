-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- PR #6075 (issue #5940). A lasting count of what the bus mirror could not save.
--
-- writes_dropped: raw-log rows plus graph writes orion-bus-mirror dropped in these five
-- minutes because that store's queue was full. The messages are still in message_count.
-- It is a floor: writes lost when the mirror stops or crashes are not in it.
-- Old rows read as 0, which there means "not counted yet", not "nothing dropped".
--
-- Order: this column, then orion-sql-writer, then orion-bus-mirror.
-- An old orion-sql-writer refuses a row that has the new field and puts it in bus_fallback_log.
--
-- Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_bus_traffic_rollup_5m_writes_dropped_v1.sql
-- Rollback: ALTER TABLE bus_traffic_rollup_5m DROP COLUMN IF EXISTS writes_dropped;

ALTER TABLE bus_traffic_rollup_5m ADD COLUMN IF NOT EXISTS writes_dropped integer NOT NULL DEFAULT 0;
