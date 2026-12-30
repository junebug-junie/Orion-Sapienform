-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- "Not interesting" on Juniper's page /emergence (services/orion-hub/scripts/emergence_routes.py).
--
-- One row per story she hid. A story is hidden while shown_again_at is null. It is about her page only: no sighting, no
-- count and no projector run reads it, and it is no verdict on Orion.
-- NOT granted to orion_readonly, and closed in orion/blind_registry.py: Orion must not read it as a score.
-- Without this table the page still loads. It says that hiding is not ready.
--
-- Additive and idempotent only (auto-applied on post-pull deploy).
-- Rollback: revert the Hub code. The table can stay; nothing else reads it.

CREATE TABLE IF NOT EXISTS public.emergence_moment_hidden (
    story_key        text PRIMARY KEY,
    hidden_at        timestamptz NOT NULL DEFAULT now(),
    shown_again_at   timestamptz
);

COMMENT ON TABLE public.emergence_moment_hidden IS
    'Stories Juniper hid on her /emergence page. Display only: no count reads it. NOT granted to orion_readonly.';
