-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub
-- Choosing turn (issue #5273): an idea shelf, a choice record, and two notes on a project.
-- Filename sorts after manual_migration_orion_project_v5.sql.
-- Additive. No GRANT. orion_readonly is not given these tables here.
--
-- orion_project_idea   a title and a why, then a card. No folder and no slot.
--   A second row with the same title, or the same from_want_id, is refused.
--   started_project_id names the project once one is opened. The idea stays in this table.
-- orion_project.close_note / close_corr / idea_id
--   close_note starts with done:, paused: or dropped:. Dropped is not a new status.
--   close_corr is the turn that ended it. idea_id names the shelf row it came from.
-- orion_project_choice one record of a choosing turn: what was shown, the order, the pick, the reason.
--   changed is true only when that turn started an idea, filled a card, or ended a project.

CREATE TABLE IF NOT EXISTS orion_project_idea (
    idea_id             text PRIMARY KEY,
    title               text NOT NULL,
    why                 text NOT NULL,
    from_want_id        text,
    created_at          timestamptz NOT NULL,
    created_corr        text NOT NULL DEFAULT '',
    first_step          text NOT NULL DEFAULT '',
    done_when           text NOT NULL DEFAULT '',
    stop_when           text NOT NULL DEFAULT '',
    needs_hecate        text NOT NULL DEFAULT '',
    started_project_id  text,
    card_corr           text,
    started_corr        text
);
CREATE UNIQUE INDEX IF NOT EXISTS orion_project_idea_title_uq ON orion_project_idea (title);
CREATE UNIQUE INDEX IF NOT EXISTS orion_project_idea_want_uq
    ON orion_project_idea (from_want_id) WHERE from_want_id IS NOT NULL;

ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS idea_id text;
ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS close_note text;
ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS close_corr text;
-- One idea opens one project. A second start can still make a folder before this row lands.
-- CONCURRENTLY: orion_project already exists, so a plain index would block its writers.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS orion_project_idea_id_uq
    ON orion_project (idea_id) WHERE idea_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS orion_project_choice (
    choice_id        text PRIMARY KEY,
    shown_full       text[] NOT NULL DEFAULT '{}',
    shown_title      text[] NOT NULL DEFAULT '{}',
    rank_order       text[] NOT NULL DEFAULT '{}',
    unranked         text[] NOT NULL DEFAULT '{}',
    pick             text NOT NULL,
    reason           text NOT NULL,
    correlation_id   text NOT NULL,
    started_by       text NOT NULL,
    created_at       timestamptz NOT NULL,
    changed          boolean NOT NULL,
    CONSTRAINT orion_project_choice_by_ck CHECK (started_by IN ('prime', 'backstop'))
);
CREATE UNIQUE INDEX IF NOT EXISTS orion_project_choice_corr_uq ON orion_project_choice (correlation_id);
