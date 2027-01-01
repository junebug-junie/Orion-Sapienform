-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-hub
-- What Orion said when something came back to them (docs/superpowers/plans/2026-12-31-way-round-build.md, part 6c).
--
-- mind_answer: one row for each showing of a question in a prompt that ran. Insert-only.
--   source_ref: what came back (mind_expectation:, curiosity_finding_bet:, reading_resonance:, act:). about_ref: what the answer is about
--               (understanding_claim:, prior:, act:).
--   answer: keep, change, let_go, not_sure (a full answer) or not_answered (Orion said nothing).
--   pursue: Orion asked to go after it. Then pursuit_id names the pursuit, or pursue_refused says why none opened.
--
-- Writers, only with WAY_ROUND_ANSWERS_ENABLED=true (it ships false): orion-durable-runs (the picture run, and Prime's answer) and orion-hub
-- (curiosity runs). While the table or its grants are missing, both start and run as before and nothing extra is asked.
--
-- Additive only, so the post-pull step applies it. Safe to run again. Then the read grant, by hand after the merge:
-- scripts/sql/2026-12-31_grant_orion_readonly_mind_answer.sql. Rollback: manual_migration_mind_answer_v1_rollback.sql.

BEGIN;

CREATE TABLE IF NOT EXISTS mind_answer (
    answer_id       text PRIMARY KEY,
    source_ref      text NOT NULL,
    about_ref       text NOT NULL,
    run_id          text NOT NULL,
    shown_count     integer NOT NULL CHECK (shown_count >= 1 AND shown_count <= 2),
    answer          text NOT NULL CHECK (answer IN ('keep', 'change', 'let_go', 'not_sure', 'not_answered')),
    reason          text NOT NULL DEFAULT '',
    pursue          boolean NOT NULL DEFAULT false,
    pursuit_id      text,
    pursue_refused  text,
    answered_at     timestamptz NOT NULL,
    CONSTRAINT mind_answer_pursue_ck CHECK (pursue = (pursuit_id IS NOT NULL OR pursue_refused IS NOT NULL)
                                            AND NOT (pursuit_id IS NOT NULL AND pursue_refused IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_mind_answer_source ON mind_answer (source_ref, about_ref);
CREATE INDEX IF NOT EXISTS idx_mind_answer_run ON mind_answer (run_id);
CREATE INDEX IF NOT EXISTS idx_mind_answer_answered_at ON mind_answer (answered_at);

COMMIT;
