-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- How far along the attention winner test is, for Orion to read (issue #5339). One row per test, written by orion-durable-runs.
--
-- The test is blind: attention_win_offer stays closed to Orion. So this table says nothing about a single win. The total is
-- rounded down to tens and moves at most once a day. An exact daily total would give the day's count by subtraction, and on a day
-- when every win counted, the wins that were not offered would be known to be held back.
--
--   state             proving (waiting for the first offer to wake Prime), running, over, failed, or changed (what Prime reads changed)
--   counted_at_least  counted wins, rounded down to tens, as of counted_on
--   guard             waiting (the clock has not started), recording, or "not recording": the last thought did not say what it
--                     could read, so a change to Prime would not be seen
--
-- Apply BEFORE deploying orion-durable-runs, then its grants (scripts/sql/2026-12-17_grant_attention_test_progress.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_attention_test_progress_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS attention_test_progress (
    test_id text PRIMARY KEY,
    state text NOT NULL,
    counted_at_least integer NOT NULL CHECK (counted_at_least % 10 = 0),
    counted_needed integer NOT NULL,
    guard text NOT NULL,
    counted_on date NOT NULL,
    updated_at timestamptz NOT NULL
);
