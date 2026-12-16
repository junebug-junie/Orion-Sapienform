-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-harness-governor, orion-hub
-- Project choice part 2, half A (issue #5273): the shelf of ideas, the scope card, and how a project ended.
-- Filename sorts after manual_migration_orion_project_v5.sql so orion_project exists.
-- Additive: a new table, and nullable columns with no default and no backfill.
--
-- orion_project_idea   one idea of Orion's. No folder and no slot. It is on the shelf until an orion_project row
--                      names it. The four card columns are all filled or all NULL (the schema checks it).
-- orion_project.idea_id     the idea this project started from. NULL on a project opened before this file.
-- orion_project.close_note  'done: ...', 'dropped: ...' or 'paused: ...', in Orion's words.
--
-- The read grant is a separate hand-applied file: scripts/sql/2026-12-16_grant_orion_readonly_orion_project_idea.sql

CREATE TABLE IF NOT EXISTS orion_project_idea (
    idea_id       text PRIMARY KEY,
    title         text NOT NULL,
    why           text NOT NULL,
    from_want_id  text,
    written_corr  text NOT NULL DEFAULT '',
    written_at    timestamptz NOT NULL,
    first_step    text,
    done_when     text,
    stop_when     text,
    needs_hecate  text,
    card_at       timestamptz
);

ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS idea_id text;
ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS close_note text;

-- One idea starts at most one project, also when two turns start it at the same moment.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_orion_project_idea
    ON orion_project (idea_id)
    WHERE idea_id IS NOT NULL;
