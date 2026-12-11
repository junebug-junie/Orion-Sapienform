-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Mind atlas Patch 1 (PR #4942). Thought paths, plus the publish counts the
-- 5-minute bus rollup needs before the mirror starts sending them.
--
-- bus_traffic_rollup_5m gains three columns. CREATE TABLE IF NOT EXISTS does
-- not add columns to a table that already exists, so these are ALTER.
-- publishes: organ + channel + count. tracts_dropped: segments the mirror
-- dropped because its publish queue was full. self_published: this mirror's
-- own orion:bus:tract messages, kept off channel_counts so that channel
-- cannot become a concept member. Old rows read as empty / zero.
--
-- bus_tract: one row per closed segment. Key (correlation_id, segment_started_at).
-- One mirror writes this table (container orion-athena-bus-mirror). The key has
-- no node. A second mirror would skip its rows as duplicates. The writer logs
-- those skips as "bus tract duplicate skips". A quiet gap starts a new segment,
-- so the same correlation id can have many rows.
-- steps is the capped list; step_count is the real count. calls, gpu, and
-- enriched_at stay null until Patch 2. Rows whose segment_started_at is older
-- than 180 days are deleted by the writer (Juniper, 2026-12-11).
--
-- Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_mind_atlas_tract_v1.sql
-- Rollback: ALTER TABLE bus_traffic_rollup_5m DROP COLUMN IF EXISTS publishes, DROP COLUMN IF EXISTS tracts_dropped, DROP COLUMN IF EXISTS self_published; DROP TABLE IF EXISTS bus_tract;

ALTER TABLE bus_traffic_rollup_5m ADD COLUMN IF NOT EXISTS publishes jsonb NOT NULL DEFAULT '[]';
ALTER TABLE bus_traffic_rollup_5m ADD COLUMN IF NOT EXISTS tracts_dropped integer NOT NULL DEFAULT 0;
ALTER TABLE bus_traffic_rollup_5m ADD COLUMN IF NOT EXISTS self_published integer NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS bus_tract (
    correlation_id      text NOT NULL,
    segment_started_at  timestamptz NOT NULL,
    ended_at            timestamptz NOT NULL,
    closed_by           text NOT NULL,
    steps               jsonb NOT NULL,
    step_count          integer NOT NULL,
    organ_count         integer NOT NULL,
    truncated           boolean NOT NULL DEFAULT false,
    calls               jsonb,
    gpu                 jsonb,
    enriched_at         timestamptz,
    PRIMARY KEY (correlation_id, segment_started_at)
);
CREATE INDEX IF NOT EXISTS ix_bus_tract_segment_started_at ON bus_tract (segment_started_at);
