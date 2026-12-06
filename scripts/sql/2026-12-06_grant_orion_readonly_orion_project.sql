-- Hand-applied after manual_migration_orion_project_v1.sql (Swing B).
-- Intended end state until D1: orion_readonly may SELECT/INSERT/UPDATE orion_project so
-- dig project open|list|close can run through ORION_MESH_EDGE_PG_DSN. D1 replaces this
-- with a dig/governor write role and drops INSERT/UPDATE here.
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
--
-- Juniper (from the host — the A1 wall only blocks Orion's door path, not host docker):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql

GRANT SELECT, INSERT, UPDATE ON public.orion_project TO orion_readonly;
