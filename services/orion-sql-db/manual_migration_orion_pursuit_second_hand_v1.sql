-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Second-hand outside marks on pursuit moments and trail reads (docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md, section 9).
-- Additive and idempotent. Deploy orion-durable-runs with named-column reads first, then apply this migration.
-- Rollback: manual_migration_orion_pursuit_second_hand_v1_rollback.sql

ALTER TABLE orion_pursuit_moment
    ADD COLUMN IF NOT EXISTS second_hand text[];

ALTER TABLE orion_pursuit_trail_read
    ADD COLUMN IF NOT EXISTS second_hand boolean NOT NULL DEFAULT false;
