-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-prediction
-- Checks Orion leaves on a lived answer (evolving-self Patch 7, orion/curiosity/answer_check.py).
--
-- self_answer_check: one row per check. Writer: orion-hub, after the run (scripts/curiosity_answer_checks.py).
--   written_at   when the answer was written
--   claim        Orion's own words
--   expected_*   what the number must be for the claim to stay true
--   refused      why it can never run (does not parse). NULL = it runs
--   retired_at   a newer answer to the same question replaced this one. NULL = live
-- self_answer_check_reading: one row per run of a check, insert-only. Writer: orion-prediction (app/answer_checks.py),
-- which runs the query read-only as orion_readonly. value and holds, or unread_reason, never both.
--
-- Additive only (post-pull auto-apply allowlist): two new tables.
-- Service grants come from config/integration/postgres_table_writers.yaml at the pull. Orion's own read grant:
--   scripts/sql/2026-12-24_grant_orion_readonly_self_answer_check.sql
CREATE TABLE IF NOT EXISTS self_answer_check (
    check_id     text PRIMARY KEY,
    run_id       text NOT NULL,
    question_id  text NOT NULL,
    slot         smallint NOT NULL,
    written_at   timestamptz NOT NULL,
    claim        text NOT NULL,
    query        text NOT NULL,
    expected_op  text CHECK (expected_op IN ('>', '<', '==', 'between')),
    expected_a   double precision,
    expected_b   double precision,
    refused      text,
    retired_at   timestamptz,
    CHECK (refused IS NOT NULL OR (expected_op IS NOT NULL AND expected_a IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS self_answer_check_reading (
    check_id       text NOT NULL,
    read_at        timestamptz NOT NULL,
    value          double precision,
    holds          boolean,
    unread_reason  text,
    PRIMARY KEY (check_id, read_at),
    CHECK ((value IS NULL) = (holds IS NULL)),
    CHECK ((value IS NULL) = (unread_reason IS NOT NULL))
);

-- Undo: DROP TABLE self_answer_check_reading; DROP TABLE self_answer_check;
