-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Orion's standing picture looks ahead, and answers for the guesses that went wrong (issue #5159).
-- Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md, parts 2 and 3. Contracts: orion/schemas/understanding.py,
-- orion/schemas/expecting.py. The guesses themselves are orion-prediction's: manual_migration_mind_expectation_v1.sql.
--
-- understanding_claim gets what a claim expects, by when, and what would end it. Empty on every claim stored before this.
-- understanding_miss_answer: what Orion said about one guess that did worse than the usual rate. Insert-only; this service writes it.
--   shown_count      1 or 2: a miss is shown at most twice
--   answer           changed, dropped, wrong_link, disputed, bad_luck or not_answered. What was stored decides, not what the model said
--   record_before    the claim's record as it was shown: ln(stated / usual) of what happened, summed over its guesses
--   wake_line        the chance at or under which a miss started a run then. Feeling sets it
--
-- The index on understanding_claim.claim_text is in manual_migration_understanding_claim_text_idx_v1.sql: that table holds rows already,
-- so the pull only builds it CONCURRENTLY, which cannot run inside this file's BEGIN/COMMIT.
--
-- Additive only (post-pull auto-apply allowlist). understanding_version.expectation_ids is not written any more: it is filled when a
-- version is read. Dropping that column is not additive, so it is left for a hand.
BEGIN;

ALTER TABLE understanding_claim ADD COLUMN IF NOT EXISTS expects text;
ALTER TABLE understanding_claim ADD COLUMN IF NOT EXISTS expect_by timestamptz;
ALTER TABLE understanding_claim ADD COLUMN IF NOT EXISTS ends_when text;

CREATE TABLE IF NOT EXISTS understanding_miss_answer (
    answer_id      text PRIMARY KEY,
    expectation_id text NOT NULL,
    root_claim_id  text NOT NULL,
    run_id         text NOT NULL,
    shown_count    integer NOT NULL CHECK (shown_count BETWEEN 1 AND 2),
    answer         text NOT NULL CHECK (answer IN ('changed', 'dropped', 'wrong_link', 'disputed', 'bad_luck', 'not_answered')),
    reason         text NOT NULL DEFAULT '',
    new_claim_id   text,
    record_before  double precision NOT NULL,
    wake_line      double precision NOT NULL CHECK (wake_line > 0 AND wake_line < 1),
    answered_at    timestamptz NOT NULL,
    CHECK ((answer = 'changed') = (new_claim_id IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS idx_understanding_miss_answer_root_claim_id ON understanding_miss_answer (root_claim_id);
CREATE INDEX IF NOT EXISTS idx_understanding_miss_answer_answered_at ON understanding_miss_answer (answered_at);

COMMIT;

-- Undo: DROP TABLE understanding_miss_answer; ALTER TABLE understanding_claim DROP COLUMN expects, DROP COLUMN expect_by, DROP COLUMN ends_when;
