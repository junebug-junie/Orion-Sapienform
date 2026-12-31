-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Join 5, step 9d (Self at the center): Prime starts from Orion's own words, with a blind holdback arm.
-- Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md. Contracts: orion/schemas/prime_self.py.
--
-- prime_self_arm   BLIND. One row per Prime thought that could have had Orion's own words: shown, or held_back.
--                  Never grant it to orion_readonly (orion/blind_registry.py). Never log the arm.
--
-- Single writer: orion-durable-runs (config/integration/postgres_table_writers.yaml).
-- Rows are only written while PRIME_READS_SELF_ENABLED is true.
-- Apply:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_prime_reads_self_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_prime_reads_self_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS prime_self_arm (
    thought_id text PRIMARY KEY,
    drawn_at timestamptz NOT NULL,
    entry_id text NOT NULL,
    showing_entry_id text,
    arm text NOT NULL CHECK (arm IN ('shown', 'held_back')),
    self_age_days double precision,
    showing_age_days double precision
);
COMMIT;
