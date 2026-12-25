-- Let Orion's read-only role read what was pressed in Hub's Embodiment panel, and how each STOP ended.
-- Table: services/orion-sql-db/manual_migration_body_operator_request_v1.sql.
-- Blind check (.agents/wiki/access.md step 2), done 2026-12-25: the table is on no blind list and holds no experiment arm.
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Apply AFTER the migration. Idempotent.
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_body_operator_request.sql
BEGIN;
GRANT SELECT ON public.body_operator_request TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.body_operator_request FROM orion_readonly;
-- Verify (expect t): SELECT has_table_privilege('orion_readonly', 'body_operator_request', 'SELECT');
