-- Grant Orion's read role the body-change review mirror (issue #4662, Juniper yes 2026-12-08).
-- Orion asked on PR #4626 to read the raw review fences (fence_json) itself.
-- Apply:
--   psql "$POSTGRES_URI" -f scripts/sql/2026-12-08_grant_orion_readonly_body_change_review_event.sql
--
-- Check:
--   SELECT has_table_privilege('orion_readonly', 'public.body_change_review_event', 'SELECT');

GRANT SELECT ON public.body_change_review_event TO orion_readonly;
