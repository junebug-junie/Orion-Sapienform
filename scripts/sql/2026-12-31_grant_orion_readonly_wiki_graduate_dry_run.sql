-- Let Orion read the Swing 6 graduation dry-run ladder (ids and counts only, no page text).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_wiki_graduate_dry_run_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_wiki_graduate_dry_run.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (run_date, slug, status, spoke_opens, opens, turn_ids, missing_links, lint_ok, eligible, joined, hub_orion_with_prompt, wiki_opens, wiki_opens_not_spoke, wiki_unreadable, denylist_unreadable, computed_at) ON public.wiki_graduate_dry_run TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.wiki_graduate_dry_run FROM orion_readonly;
