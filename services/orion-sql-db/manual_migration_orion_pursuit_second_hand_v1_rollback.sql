-- Rollback for manual_migration_orion_pursuit_second_hand_v1.sql.
-- Destructive: drops second-hand mark columns. Juniper's explicit yes required before running.

ALTER TABLE orion_pursuit_trail_read
    DROP COLUMN IF EXISTS second_hand;

ALTER TABLE orion_pursuit_moment
    DROP COLUMN IF EXISTS second_hand;
