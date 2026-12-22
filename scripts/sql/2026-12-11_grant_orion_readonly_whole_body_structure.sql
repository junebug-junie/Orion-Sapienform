-- orion_readonly SELECT on the Layer 2 hourly table (PR #4972 / issue #4886).
--
-- whole_body_structure_hourly: one row per scored hour. Hub already reads it as a
-- service role. Orion's read-only role cannot, so a live census of missed hours
-- had to be taken on our word. This opens that table for SELECT only.
--
-- Not auto-applied. Operator, from the host, after the table exists:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql

BEGIN;

GRANT SELECT ON public.whole_body_structure_hourly TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.whole_body_structure_hourly FROM orion_readonly;
--
-- Verify (expect t, f):
--   SELECT has_table_privilege('orion_readonly', 'public.whole_body_structure_hourly', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.whole_body_structure_hourly', 'INSERT');
