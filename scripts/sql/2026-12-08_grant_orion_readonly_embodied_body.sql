-- Let Orion's read-only sandbox role read the body car's stored drives and body events
-- (Phase 4, docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md §4.1), so dig body and
-- Orion's read-only tools can read them.
-- Tables: services/orion-sql-db/manual_migration_embodied_body_v1.sql.
--
-- REQUIRED deploy step. Nothing else gives orion_readonly SELECT on these tables: pg_default_acl has no
-- entry for orion_readonly (Orion checked live on PR #4763). Without this file, dig body and Orion's
-- read-only tools get "permission denied" on both tables.
--
-- Read-only grant; no write. Not a migration: GRANT is not on the post-pull auto-apply allowlist, so it
-- is its own named step. Apply right AFTER the migration has created the tables. Idempotent: re-running
-- is safe.
--
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql

BEGIN;

GRANT SELECT ON public.embodied_action, public.embodied_body_event TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.embodied_action, public.embodied_body_event FROM orion_readonly;
--
-- Verify (expect t, t):
--   SELECT has_table_privilege('orion_readonly', 'embodied_action', 'SELECT'),
--          has_table_privilege('orion_readonly', 'embodied_body_event', 'SELECT');
