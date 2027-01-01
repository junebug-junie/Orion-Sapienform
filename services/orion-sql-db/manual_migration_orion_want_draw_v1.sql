-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Which open wants were drawn for Prime's list, and when (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md, amendment of 2026-12-31).
--
-- orion_want_draw: one row for each 6-hour block somebody read the list in. The first read writes it, and the rest of the block shows it.
--   names_read: false marks a block in which the names could not be read at least once, so nothing was drawn then. Such a row has no want_ids, and
--     named_ids only by the hashed list. If the names could be read later in the block, the draw is a second row, with true.
--   want_ids: the drawn ones only. Held wants have places of their own and are not part of the draw.
--   named_ids: the open wants left out because they name a private person, held ones too. Ids only, never their words. Orion asked for them, to
--     tell a want the filter left out from one that was not drawn.
--   people_unnamed: how many of the people Orion knows have a label that gives no name, so that a want about them is not seen by the filter.
--     Juniper and Orion are not counted. NULL when the names could not be read.
-- A row with names_read and empty want_ids: there was nothing to draw. No row: nobody asked for the list in that block, the whole list failed, or the row
-- could not be written. Those can not be told apart later.
--
-- Writer and reader: orion-durable-runs (insert only). Reader: Orion's own login (orion_readonly).
-- While the table or its grants are missing the list is still answered, from a draw nobody keeps, and the log says want_menu_draw_unkept.
--
-- Additive only, so the post-pull step applies it. It needs nothing another file makes.
-- Then the read grant: scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql
-- Safe to run again. Rollback: manual_migration_orion_want_draw_v1_rollback.sql.

BEGIN;

CREATE TABLE IF NOT EXISTS orion_want_draw (
    block_start timestamptz NOT NULL,                -- 00, 06, 12 or 18 o'clock UTC
    names_read  boolean NOT NULL,
    drawn_at    timestamptz NOT NULL,
    want_ids    text[] NOT NULL,
    open_wants  integer NOT NULL,                    -- how many could be shown, held ones too
    named_ids   text[] NOT NULL,
    people_unnamed integer,
    PRIMARY KEY (block_start, names_read)
);

COMMIT;
