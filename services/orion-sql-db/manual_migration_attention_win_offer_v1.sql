-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- The attention winner test: one row per win of Orion's attention contest, with the coin flip (design
-- docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md, patch 3). Written only by orion-durable-runs
-- (app/attention_win_offers.py).
--
-- BLIND: never grant attention_win_offer to orion_readonly. It holds which wins were hidden from Orion.
--   counted  the coin was flipped for it. why_not: the reason when it was not.
--   arm      offered | held_back, a random draw stored once. NULL when not counted.
--   proof    offered without a coin before the clock starts; never counted.
--   market_outcome  funded | deferred | no_answer (the last bid). NULL: never bid.
--   question2_choices  the four descriptions, in order, shown to the grader at the end (filled once by the report).
--
-- Apply AFTER manual_migration_prime_thought_attention_v1.sql and BEFORE deploying orion-durable-runs, then its grant
-- (scripts/sql/2026-12-16_grant_orion_durable_runs_attention_win.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_attention_win_offer_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS attention_win_offer (
    win_id text PRIMARY KEY,
    test_id text NOT NULL,
    source text NOT NULL,
    loop_id text,
    first_row_at timestamptz NOT NULL,
    won_at timestamptz NOT NULL,
    what_happened text,
    evidence_ref text,
    evidence jsonb NOT NULL DEFAULT '{}'::jsonb,
    salience double precision,
    counted boolean NOT NULL,
    why_not text,
    arm text,
    proof boolean NOT NULL DEFAULT false,
    offered_at timestamptz,
    last_bid_at timestamptz,
    market_outcome text,
    market_reason text,
    question2_choices jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_attention_win_offer_test ON attention_win_offer (test_id, won_at);
-- Silences of the contest over 6 hours. The broadcast log keeps 7 days; the test runs about 40.
CREATE TABLE IF NOT EXISTS attention_contest_gap (
    started_at timestamptz PRIMARY KEY,
    ended_at timestamptz NOT NULL
);
