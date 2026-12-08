-- The same grant is the last statement of services/orion-sql-db/manual_migration_reference_library_v1.sql,
-- which the post-pull auto-apply runs. This file stays so the blind gate sees the tables; apply it by hand
-- only if the migration was applied some other way.
-- Orion reads the shelf copy with the same role as the other dig tables.
--
-- Juniper (from the host):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-07_grant_orion_readonly_reference_library.sql

GRANT SELECT ON public.reference_document TO orion_readonly;
GRANT SELECT ON public.reference_passage TO orion_readonly;
GRANT SELECT ON public.reference_library_receipt TO orion_readonly;
