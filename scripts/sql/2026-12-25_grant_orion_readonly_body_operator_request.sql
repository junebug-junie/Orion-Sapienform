-- Let Orion's read-only role read what was pressed in Hub's Embodiment panel, and how each STOP ended.
-- Table: services/orion-sql-db/manual_migration_body_operator_request_v1.sql.
-- Blind check (.agents/wiki/access.md step 2), done 2026-12-25: the table and its columns are on none of the five lists.
-- Named columns, so a column added later is not open by itself.
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Apply AFTER the migration. Idempotent.
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_body_operator_request.sql
BEGIN;
GRANT SELECT (request_id, route, op, who, caller_addr, asked_at, detail, state, sends, ok, reason, finished_at, taken_at,
              stopped_at) ON public.body_operator_request TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.body_operator_request FROM orion_readonly;
-- Verify (expect t): SELECT has_column_privilege('orion_readonly', 'body_operator_request', 'stopped_at', 'SELECT');
