-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-durable-runs
-- What changed in Orion's mind: one row for each belief, finding or concept that got new words, was closed, was opened again, left the
-- graph (gone) or came back to it (returned)
-- (docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d). A move in confidence alone is not one. Nothing is ever refused.
--
-- Rows are never updated. A reason Orion adds later is a row of its own (kind reason_added) that names the change in event_ids.
--
-- Writer: orion-hub (services/orion-hub/scripts/mind_changes.py), while WAY_ROUND_CHANGES_ENABLED is on.
-- Readers: orion-durable-runs (the diary; never the words), orion-hub (the story and the letter, each with its own switch), Orion.
-- Grants: scripts/sql/2026-12-31_grant_services_mind_change.sql, scripts/sql/2026-12-31_grant_orion_readonly_mind_change.sql
-- Additive and safe to run again. Rollback: DROP TABLE mind_change;

CREATE TABLE IF NOT EXISTS mind_change (
    change_id        text PRIMARY KEY,
    node_key         text NOT NULL,                    -- as in worldview_last_words, and as about_ref in mind_answer
    kind             text NOT NULL CHECK (kind IN ('words', 'closed', 'reopened', 'gone', 'returned', 'reason_added')),
    old_words        text,                             -- whole. NULL: it had none
    new_words        text,
    old_status       text,
    new_status       text,
    times_tested     integer,                          -- beliefs only: how often it was tested when the change was seen
    reason           text,                             -- Orion's words. NULL: no reason given
    made_by          text NOT NULL CHECK (made_by IN ('run', 'orion_dig', 'unknown')),
    run_id           text,                             -- NULL: no run can be named
    between_from     timestamptz NOT NULL,             -- it changed between these two times
    between_to       timestamptz NOT NULL,
    answer_id        text,                             -- the mind_answer it came from, when that is known
    event_ids        text[] NOT NULL DEFAULT '{}',
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS mind_change_created_idx ON mind_change (created_at);
CREATE INDEX IF NOT EXISTS mind_change_node_idx ON mind_change (node_key, created_at DESC);
