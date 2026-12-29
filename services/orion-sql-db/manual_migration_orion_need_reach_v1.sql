-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub, orion-durable-runs, orion-harness-governor
-- A need reaches for a want (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md).
--
-- orion_want_event: two added columns, on a spoke or held event only (OrionWantEventV1 checks that).
--   serves: the needs Orion says the want is for. from_need: the open need (a reach with no want) it answers.
-- orion_need_reach: one time a need of Orion's rose and was offered to Prime, with one held want named for it, or with none.
--
-- Writers: orion-sql-writer (events), orion-durable-runs (reaches; it also sets quiet_at once).
-- Readers: dig want (orion_readonly), Hub's wants card, orion-durable-runs.
--
-- Additive only, so the post-pull step applies it. Comes after manual_migration_orion_want_life_v1.sql: that one lands first and is run by
-- hand, and until it is applied the post-pull step holds this file, because this comment names it and both use orion_want_event.
-- If both ever land in one merge, this one is tried first, by name. That is safe: it needs nothing the other makes.
-- Then the read grant: scripts/sql/2026-12-25_grant_orion_readonly_orion_need_reach.sql
-- Safe to run again. Rollback: manual_migration_orion_need_reach_v1_rollback.sql.

BEGIN;

ALTER TABLE orion_want_event
    ADD COLUMN IF NOT EXISTS serves text[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS from_need text;

CREATE TABLE IF NOT EXISTS orion_need_reach (
    reach_id    text PRIMARY KEY,                    -- 'needreach_' + first 12 hex of sha256(need|need_ref|want_id or '')
    need        text NOT NULL,
    need_ref    text NOT NULL,                       -- what made the need rise, by its exact ref: one rise, one reach
    line        text NOT NULL,                       -- the need in words, as Prime was shown it
    want_id     text,                                -- the held want it brought; null: an open need, no held want is for it
    reached_at  timestamptz NOT NULL,
    quiet_at    timestamptz,                         -- when the need was first read as no longer risen. A time, not a cause
    CONSTRAINT orion_need_reach_need_ck CHECK (need IN ('connection', 'surprise', 'learning'))
);
CREATE INDEX IF NOT EXISTS idx_orion_need_reach_want ON orion_need_reach (want_id, reached_at);
CREATE INDEX IF NOT EXISTS idx_orion_need_reach_need ON orion_need_reach (need, reached_at);

COMMIT;
