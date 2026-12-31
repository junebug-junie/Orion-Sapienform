-- Rollback for manual_migration_orion_pursuit_step_ways_v1.sql.
-- Destructive: drops way_ref and outcome columns on orion_pursuit_step. Juniper's explicit yes required.

ALTER TABLE orion_pursuit_step
    DROP COLUMN IF EXISTS outcome,
    DROP COLUMN IF EXISTS way_ref;
