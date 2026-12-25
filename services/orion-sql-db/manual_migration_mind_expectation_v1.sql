-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- Expecting (mind design step 3, issue #5159; docs/superpowers/specs/2026-12-24-expecting-loop-design.md, PR #5885).
-- What Orion's standing picture said is more or less likely than usual, and how it turned out. Contracts: orion/schemas/expecting.py.
-- Built switched off (UNDERSTANDING_EXPECTING_ENABLED=false): the replay of 2026-12-24 said these guesses do not beat the usual rate.
-- With the switch off nothing reads or writes these tables, so the service runs without them.
--
-- Single writer: orion-prediction. Both tables are insert-only: a result is a row of its own, never a change to a guess.
-- picture_shown false: the same model asked the same thing without the picture. That row is the comparison; no claim gets credit for it.
--
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_mind_expectation_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS mind_expectation (
    expectation_id text PRIMARY KEY,
    pair_id text NOT NULL,
    run_id text NOT NULL,
    version_id text NOT NULL,
    picture_shown boolean NOT NULL,
    item_key text NOT NULL,
    family text NOT NULL,
    item_text text NOT NULL,
    act_id text,
    orion_can_cause boolean NOT NULL DEFAULT false,
    usual double precision NOT NULL,
    usual_n integer NOT NULL,
    word text NOT NULL,
    stated_p double precision NOT NULL,
    reason text,
    claims jsonb NOT NULL DEFAULT '[]'::jsonb,
    model_id text NOT NULL,
    placed_at timestamptz NOT NULL,
    deadline timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS mind_expectation_result (
    expectation_id text PRIMARY KEY REFERENCES mind_expectation (expectation_id),
    result text NOT NULL,
    unknown_why text,
    seen_ref text,
    surprise double precision,
    weight double precision,
    settled_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_run_id ON mind_expectation (run_id);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_version_id ON mind_expectation (version_id);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_deadline ON mind_expectation (deadline);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_result_settled_at ON mind_expectation_result (settled_at);
COMMIT;
