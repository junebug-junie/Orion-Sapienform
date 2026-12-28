-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Optional way_ref and structured outcome on pursuit try steps
-- (docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md).
-- Additive and idempotent. Safe with named-column reads in pursuit_store.py.
-- Rollback: manual_migration_orion_pursuit_step_ways_v1_rollback.sql

ALTER TABLE orion_pursuit_step
    ADD COLUMN IF NOT EXISTS way_ref text;

ALTER TABLE orion_pursuit_step
    ADD COLUMN IF NOT EXISTS outcome text
    CHECK (outcome IS NULL OR outcome IN ('worked', 'did_not', 'cannot_tell'));
