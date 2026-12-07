-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- The daily census filters vision_scene_inventory on observed_at alone.
-- vision_scene_inventory_stream_observed_idx is (stream_id, observed_at DESC).
-- That index cannot serve a predicate that does not name stream_id, so the
-- census falls back to a sequential scan.
--
-- Orion's live pass on 2026-12-06: 302k rows in the 14-day window, 125.9 s
-- cold (over CLOCK_STATEMENT_TIMEOUT of 120 s), about 2 s once the pages were
-- warm. A timeout is stored as skip_reason statement_timeout. This index is
-- the scan fix. It does not raise the 120 s cap.
--
-- CONCURRENTLY so the build does not take a write lock. Run with psql
-- autocommit. Do not wrap this file in BEGIN/COMMIT.
--
-- Additive and auto-appliable (CREATE INDEX CONCURRENTLY). It does not depend
-- on the rhythm phase-check rewrite. That rewrite is
-- scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql, outside this
-- directory, so a refused DROP CONSTRAINT cannot hold this index.
--
-- Apply (psql autocommit; do not wrap in BEGIN/COMMIT):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_vision_scene_inventory_observed_at_idx.sql
--
-- Rollback:
--   DROP INDEX CONCURRENTLY IF EXISTS vision_scene_inventory_observed_at_idx;

CREATE INDEX CONCURRENTLY IF NOT EXISTS vision_scene_inventory_observed_at_idx
    ON public.vision_scene_inventory USING btree (observed_at);
