-- Rollback for manual_migration_prediction_action_bet_ways_v1.sql.
-- Destructive: drops way-bet columns. Juniper's explicit yes required before running.

ALTER TABLE prediction_action_bet
    DROP COLUMN IF EXISTS prompted,
    DROP COLUMN IF EXISTS settled_by,
    DROP COLUMN IF EXISTS prior,
    DROP COLUMN IF EXISTS expires_at;
