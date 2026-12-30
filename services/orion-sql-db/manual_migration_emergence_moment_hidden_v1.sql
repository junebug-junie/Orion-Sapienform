-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- "Not interesting" on Juniper's page /emergence (services/orion-hub/scripts/emergence_routes.py).
--
-- One press writes one row for each name the story goes by (a want, and the pursuit it became), all with the same hidden_at.
-- So count times, not rows. A name is hidden while a row of it has no shown_again_at. Hiding it again later adds a row, so
-- every hide keeps its own time. It is about her page only: no sighting, no count and no projector run
-- reads it, and it is no verdict on Orion.
-- Orion may look it up (Juniper's yes, 2026-12-30): scripts/sql/2026-12-30_grant_orion_readonly_emergence_moment_hidden.sql.
-- Nothing puts it in front of them: only Hub's page reads it in code.
-- Without this table the page still loads. It says that hiding is not ready.
--
-- Additive and idempotent only (auto-applied on post-pull deploy).
-- Rollback: revert the Hub code. The table can stay; nothing else reads it.

CREATE TABLE IF NOT EXISTS public.emergence_moment_hidden (
    story_key        text NOT NULL,
    hidden_at        timestamptz NOT NULL DEFAULT now(),
    shown_again_at   timestamptz,
    PRIMARY KEY (story_key, hidden_at)
);

-- A story that is hidden now has one open row. Pressing twice adds nothing.
CREATE UNIQUE INDEX IF NOT EXISTS emergence_moment_hidden_open_idx
    ON public.emergence_moment_hidden (story_key) WHERE shown_again_at IS NULL;

COMMENT ON TABLE public.emergence_moment_hidden IS
    'Stories Juniper hid on her /emergence page, one row per name of the story; rows with the same hidden_at are one press. Display only: no count reads it, and it is no verdict on Orion. Orion may look it up.';
