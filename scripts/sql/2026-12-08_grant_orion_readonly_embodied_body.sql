-- Let Orion's read-only sandbox role read the body car's stored drives and body events
-- (Phase 4, docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md §4.1), so dig body and
-- Orion's read-only tools can read them.
-- Tables: services/orion-sql-db/manual_migration_embodied_body_v1.sql.
--
-- The postgres role's default privileges already give orion_readonly SELECT on new tables (checked live
-- 2026-11-24 for substrate_node_signal_history). This file makes the grant explicit, so it does not
-- depend on that default surviving a rebuild of the database.
--
-- Read-only grant; no write. Not a migration: GRANT is not on the post-pull auto-apply allowlist.
-- Apply AFTER the migration has created the tables. Idempotent: re-running is safe.
--
-- Apply (from the host):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql

BEGIN;

GRANT SELECT ON public.embodied_action, public.embodied_body_event TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.embodied_action, public.embodied_body_event FROM orion_readonly;
--
-- Verify (expect t, t):
--   SELECT has_table_privilege('orion_readonly', 'embodied_action', 'SELECT'),
--          has_table_privilege('orion_readonly', 'embodied_body_event', 'SELECT');
