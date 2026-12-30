-- Let Orion read the values they named after a choice (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30,
-- part 4). dig values reads it.
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_prime_choice_value_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column. A question that chance held back is stored like any other that was chosen, so the row does not tell its arm.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (thought_id, thought_at, named_at, status, value_id, why, chose, text_version, reason, recorded_at) ON public.prime_choice_value TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.prime_choice_value FROM orion_readonly;
