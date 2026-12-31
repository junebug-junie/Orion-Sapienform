-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Wonders W4 / test 3: Prime reads the positions Orion has lived by, held back from 1 thought in 5.
-- Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md. Contracts: orion/schemas/prime_positions.py.
--
-- prime_position_arm   BLIND. One row per Prime thought that could have had them: shown, or held_back.
--                      Never grant it to orion_readonly (orion/blind_registry.py). salt and thought_id together give the arm.
--
-- Single writer: orion-durable-runs (config/integration/postgres_table_writers.yaml).
-- No row is written while POSITIONS_OPEN is False (orion/curiosity/wonder_mine.py).
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_prime_reads_positions_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS prime_position_arm (
    thought_id text PRIMARY KEY,
    drawn_at timestamptz NOT NULL,
    arm text NOT NULL CHECK (arm IN ('shown', 'held_back')),
    salt text NOT NULL,
    stand_refs text[] NOT NULL
);
COMMIT;
