-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Understanding Steps 1b and 2 (issue #5159): Orion's standing picture reaches Prime, and the chat turn's Intent.
-- Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md. Contracts: orion/schemas/understanding.py.
--
-- understanding_version.stored_at   when the row was stored. created_at is when its run read the events, which can be hours
--                                   earlier, because the run waits for a model seat. A version from before this file stays
--                                   NULL, and is then never made into an experience.
-- prime_picture_arm                 BLIND. One row per Prime thought that could have had the picture: was it shown, or held back.
--                                   Never grant it to orion_readonly (orion/sky_trail/blind.py). Never log the arm.
-- intent_head_start                 one row per message of Juniper's while INTENT_HEAD_START_ENABLED is on: did the turn start
--                                   from the picture, or run Mind as before, and why.
--
-- Single writer of all three: orion-durable-runs. Rows are only written while the switches are on.
-- Its rights come from config/integration/postgres_table_writers.yaml. Orion's reads:
-- scripts/sql/2026-12-24_grant_orion_readonly_intent_head_start.sql.
-- Apply:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_understanding_reaches_prime_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_understanding_reaches_prime_v1.sql
-- Additive and idempotent; re-running is safe. Apply after manual_migration_understanding_v1.sql.
BEGIN;
ALTER TABLE understanding_version ADD COLUMN IF NOT EXISTS stored_at timestamptz;
ALTER TABLE understanding_version ALTER COLUMN stored_at SET DEFAULT now();
CREATE TABLE IF NOT EXISTS prime_picture_arm (
    thought_id text PRIMARY KEY,
    drawn_at timestamptz NOT NULL,
    version_id text NOT NULL,
    arm text NOT NULL CHECK (arm IN ('shown', 'held_back')),
    picture_age_sec double precision NOT NULL,
    concern_ids text[] NOT NULL  -- Prime's concerns that the claims in the picture's text are about
);
CREATE TABLE IF NOT EXISTS intent_head_start (
    correlation_id text PRIMARY KEY,
    at timestamptz NOT NULL,
    outcome text NOT NULL CHECK (outcome IN ('used', 'fallback')),
    reason text,
    version_id text,
    picture_age_sec double precision,
    gather_ms double precision NOT NULL,
    mind_ms double precision,
    CHECK ((outcome = 'fallback') = (reason IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_intent_head_start_at ON intent_head_start (at);
COMMIT;
