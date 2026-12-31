-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- Per-bet expiry, starting prior, settled_by, and prompted on prediction_action_bet
-- (docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md).
-- Additive and idempotent. Empty prior = Beta(1, 1) (no backfill, no Zelda quote change).
-- Rollback: manual_migration_prediction_action_bet_ways_v1_rollback.sql

ALTER TABLE prediction_action_bet
    ADD COLUMN IF NOT EXISTS expires_at timestamptz;

ALTER TABLE prediction_action_bet
    ADD COLUMN IF NOT EXISTS prior jsonb;

ALTER TABLE prediction_action_bet
    ADD COLUMN IF NOT EXISTS settled_by text;

ALTER TABLE prediction_action_bet
    ADD COLUMN IF NOT EXISTS prompted boolean;
