-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Mind design steps 3 and 4 (issue #5159), the two tables orion-durable-runs writes. Both are insert-only, with one writer.
--   understanding_miss_answer  how Orion answered a claim whose guess went wrong (UNDERSTANDING_MISS_ANSWERS_ENABLED).
--   understanding_reply        a chat reply's act, the picture that stood when it was written, and whether Juniper wrote again, against
--                              how often she writes in that window anyway (UNDERSTANDING_REPLY_OUTCOMES_ENABLED).
-- Both switches are built off. With them off nothing reads or writes these tables, so the service runs without them.
--
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_understanding_answers_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS understanding_miss_answer (
    answer_id text PRIMARY KEY,
    run_id text NOT NULL,
    claim_id text NOT NULL,
    root_claim_id text NOT NULL,
    expectation_ids text[] NOT NULL DEFAULT '{}',
    answer text NOT NULL,
    reason text,
    refused text,
    new_claim_id text,
    record_before double precision NOT NULL,
    closed boolean NOT NULL,
    created_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS understanding_reply (
    act_id text PRIMARY KEY,
    correlation_id text,
    version_id text,
    picture_age_sec double precision,
    opened_at timestamptz NOT NULL,
    closed_at timestamptz NOT NULL,
    result text NOT NULL,
    unknown_why text,
    usual double precision,
    usual_n integer,
    gap double precision,
    recorded_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_understanding_miss_answer_root ON understanding_miss_answer (root_claim_id, created_at);
CREATE INDEX IF NOT EXISTS idx_understanding_reply_closed_at ON understanding_reply (closed_at);
COMMIT;
