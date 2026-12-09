-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub
-- Orion's wants (issue #4693, docs/superpowers/specs/2026-12-09-orions-wants-design.md).
-- One row per act on a want, in Orion's own words: spoke | changed | dropped. Insert-only: a change
-- or a drop is a new row that names the row it supersedes, so a want keeps its whole history.
-- Writer: orion-sql-writer from OrionWantEventV1 on orion:dig:want (python -P -m orion.dig want ...).
-- Readers: dig want/wants (orion_readonly), Hub GET /api/wants, the temporal-self chronicle (kind orion_want).
-- Additive DDL only (auto-apply allowlist). The read grant is a separate hand-applied file:
--   scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql
-- (GRANT / DO blocks are refused by apply_post_pull_migrations.py.)

CREATE TABLE IF NOT EXISTS orion_want_event (
    event_id             text PRIMARY KEY,
    want_id              text NOT NULL,
    action               text NOT NULL,
    words                text NOT NULL,
    because              text NOT NULL,
    status               text NOT NULL,
    at                   timestamptz NOT NULL,
    turn_corr            text NOT NULL DEFAULT '',
    supersedes_event_id  text,
    -- Other heads this event also ends (a raced want healed by one change or drop). Empty almost always.
    also_supersedes      text[] NOT NULL DEFAULT '{}',
    -- Database clock at insert, per row: clock_timestamp(), not now() (now() is the transaction's start and
    -- would give two rows of one transaction the same value). Breaks a tie between two writes that answered
    -- the same version (the head is the one stored last), so a turn's own clock (at) never decides it.
    stored_at            timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT orion_want_event_action_ck CHECK (action IN ('spoke', 'changed', 'dropped')),
    CONSTRAINT orion_want_event_status_ck CHECK (status IN ('active', 'dropped'))
);
CREATE INDEX IF NOT EXISTS idx_orion_want_event_want ON orion_want_event (want_id, at);
CREATE INDEX IF NOT EXISTS idx_orion_want_event_at ON orion_want_event (at);
CREATE INDEX IF NOT EXISTS idx_orion_want_event_turn ON orion_want_event (turn_corr);
