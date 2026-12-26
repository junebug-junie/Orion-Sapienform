-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs
-- Living memory, build 1: the reading, sql-writer's check and the report all find a turn's recalls by corr_id.
-- CONCURRENTLY: recall_telemetry is live (128 MB, 93,856 rows on 2026-12-25), and recall waits for its own insert before it
-- answers. This build never blocks that insert. Alone in its file so an interrupted build can be cleaned up and run again.
-- Undo: DROP INDEX CONCURRENTLY idx_recall_telemetry_corr_id;
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_recall_telemetry_corr_id ON recall_telemetry (corr_id);
