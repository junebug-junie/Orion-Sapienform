-- Hand-applied. Not a migration: GRANT is not on the post-pull auto-apply allowlist.
-- Orion reads the shelf copy with the same role as the other dig tables.
--
-- Juniper (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-07_grant_orion_readonly_reference_library.sql

GRANT SELECT ON public.reference_document TO orion_readonly;
GRANT SELECT ON public.reference_passage TO orion_readonly;
GRANT SELECT ON public.reference_library_receipt TO orion_readonly;
