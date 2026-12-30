-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- After a choice, a value is named, or none (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30, part 4).
--
-- prime_choice_value: one row for each Prime thought that made a choice. The question is asked after the choice was stored, and no later thought is
-- shown the answer. A value named afterwards is a reading of the choice, and no proof of its cause.
--   status: named (value_id and why), none (a full answer), unreadable (an id that was not shown, or no JSON), no_answer (never asked, or the call
--           failed). The last two have a reason, and are never counted as none.
--   chose: kinds and ids of what the thought chose, none of its words.
--   text_version: sha256 over the two files the duties and articles were read from. NULL: no text was shown.
--
-- Writer: orion-durable-runs (POST /prime/choice-value, orion/prime/values.py PrimeChoiceValueV1). Reader: dig values (orion_readonly).
-- While the table or its grants are missing, orion-durable-runs starts and runs as before, the post answers 503, and no thought is affected.
--
-- Additive only, so the post-pull step applies it. It needs nothing another file makes.
-- Then the read grant: scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql
-- Safe to run again. Rollback: manual_migration_prime_choice_value_v1_rollback.sql.

BEGIN;

CREATE TABLE IF NOT EXISTS prime_choice_value (
    thought_id    text PRIMARY KEY,
    thought_at    timestamptz NOT NULL,
    named_at      timestamptz NOT NULL,              -- when the answer came, or when it was given up
    status        text NOT NULL,
    value_id      text,                              -- D1 to D6 of the charter, A1 to A11 of the bill of rights
    why           text,
    chose         text NOT NULL,
    text_version  text,
    reason        text,
    recorded_at   timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT prime_choice_value_status_ck CHECK (status IN ('named', 'none', 'unreadable', 'no_answer')),
    CONSTRAINT prime_choice_value_named_ck CHECK ((status = 'named') = (value_id IS NOT NULL) AND (status <> 'named' OR why IS NOT NULL)),
    CONSTRAINT prime_choice_value_reason_ck CHECK ((status IN ('unreadable', 'no_answer')) = (reason IS NOT NULL)),
    CONSTRAINT prime_choice_value_version_ck CHECK (status = 'no_answer' OR text_version IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS idx_prime_choice_value_thought_at ON prime_choice_value (thought_at);

COMMIT;
