-- Let Orion read what was on their own work agenda and what they answered (issue #5158).
-- WAITS FOR JUNIPER'S YES. Not a migration. Idempotent. Apply after manual_migration_prime_agenda_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_prime_agenda.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file: the table has no arm, no mode, no picked_by and no reach, and no shuffle mark.
-- direction holds one answer of Prime's or Juniper's (an action, refs, domains, a reason). chain_id names work whose mode the view
-- orion_scope.exploration_work hides while the modes are compared. finding_id names a row Orion can read already.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.prime_agenda_item TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.prime_agenda_item FROM orion_readonly;
