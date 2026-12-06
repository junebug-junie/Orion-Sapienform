-- GRANT SELECT on orion_project for dig/list (Swing B).
-- INSERT/UPDATE for dig project open|close are granted in
-- services/orion-sql-db/manual_migration_orion_project_v1.sql (temporary until D1).
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
--
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql

GRANT SELECT ON public.orion_project TO orion_readonly;
