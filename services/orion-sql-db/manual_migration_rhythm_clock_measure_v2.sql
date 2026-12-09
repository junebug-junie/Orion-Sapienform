-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Layer A1 round 3. Additive columns only. A database that already ran v1
-- does not pick up new columns from CREATE TABLE IF NOT EXISTS.
--
-- source_first_tick_at / source_coverage_sec: the span the source filled
-- inside one window. phase_carried_from: the window_end a copied phase came
-- from. The daily pass omits these columns from INSERT until they exist.
--
-- This file has no DROP CONSTRAINT. The phase-check rewrite is
-- scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql and is applied
-- by hand after this file. A DROP CONSTRAINT in this directory is refused by
-- post-pull auto-apply and holds every later file, including
-- manual_migration_vision_scene_inventory_observed_at_idx.sql.
--
-- Apply (autocommit; safe to re-run):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_rhythm_clock_measure_v2.sql

ALTER TABLE rhythm_clock_measure
    ADD COLUMN IF NOT EXISTS source_first_tick_at timestamptz,
    ADD COLUMN IF NOT EXISTS source_coverage_sec double precision,
    ADD COLUMN IF NOT EXISTS phase_carried_from timestamptz;
