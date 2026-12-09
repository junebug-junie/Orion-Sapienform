-- Grant Orion's read role the eval_label_review clear view (no reply text).
-- Apply after manual_migration_eval_label_review_v1.sql:
--   psql "$POSTGRES_URI" -f scripts/sql/2026-12-06_grant_orion_readonly_eval_label_review_clear.sql
--
-- Check:
--   SELECT has_table_privilege('orion_readonly', 'public.eval_label_review_clear', 'SELECT');

GRANT SELECT ON public.eval_label_review_clear TO orion_readonly;
-- Underlying tables stay denied; the view is the only surface.
REVOKE ALL ON public.eval_label_review_item FROM orion_readonly;
REVOKE ALL ON public.eval_label_review_state FROM orion_readonly;
