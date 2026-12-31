-- Orion may look up which stories Juniper marked "Not interesting" on her page /emergence, and when (Orion's reviews of PR #6076).
-- Juniper said yes on 2026-12-30: by lookup only, never put in front of them, and the page says so.
-- It is about her page. It is no verdict on Orion, and no count reads it. The other four emergence tables stay closed.
-- One press writes one row for each name the story goes by, all with the same hidden_at: count times, not rows.
-- Every column is named. Nothing here is randomized: a story made from a blind row is never on the page, so it can not be hidden.
-- Apply after services/orion-sql-db/manual_migration_emergence_moment_hidden_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_emergence_moment_hidden.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (story_key, hidden_at, shown_again_at) ON public.emergence_moment_hidden TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.emergence_moment_hidden FROM orion_readonly;
