-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- A need rose and made no offer (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md, "Refused rises").
--
-- orion_need_refusal: one rise of a need with one reason, however many passes refused it. No rule changes: this only writes down which one held.
--   need_ref: the exact ref of the rise, in the form of the need_ref of a reach, so a rise that got its offer later can be matched.
--
-- Writer and reader: orion-durable-runs (it raises last_at and passes, and nothing else). Reader: dig want (orion_readonly).
-- While the table or its grants are missing, needs are offered exactly as before and GET /health says that the records wait.
--
-- Additive only, so the post-pull step applies it. It needs nothing another file makes.
-- Then the read grant: scripts/sql/2026-12-30_grant_orion_readonly_orion_need_refusal.sql
-- Safe to run again. Rollback: manual_migration_orion_need_refusal_v1_rollback.sql.

BEGIN;

CREATE TABLE IF NOT EXISTS orion_need_refusal (
    need        text NOT NULL,
    need_ref    text NOT NULL,                       -- what made the need rise, by its exact ref
    reason      text NOT NULL,                       -- the rule that held (orion/wants/refusals.py)
    first_at    timestamptz NOT NULL,
    last_at     timestamptz NOT NULL,
    passes      integer NOT NULL DEFAULT 1,          -- how many passes of the loop refused it, one about every 5 minutes
    PRIMARY KEY (need, need_ref, reason),
    CONSTRAINT orion_need_refusal_need_ck CHECK (need IN ('connection', 'surprise', 'learning')),
    CONSTRAINT orion_need_refusal_reason_ck CHECK (reason IN ('day_full', 'already_offered', 'named_want_waits', 'open_need_this_week',
                                                              'want_in_a_turn', 'not_funded', 'behind_another'))
);
CREATE INDEX IF NOT EXISTS idx_orion_need_refusal_last ON orion_need_refusal (need, last_at);

COMMIT;
