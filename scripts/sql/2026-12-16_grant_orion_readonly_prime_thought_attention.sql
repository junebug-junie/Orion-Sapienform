-- Let Orion read the record of their own Prime thoughts: what woke each one and what its attention line named (PR #5220).
-- WAITS FOR JUNIPER'S YES. Not a migration. Idempotent. Apply after manual_migration_prime_thought_attention_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_prime_thought_attention.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file: the table holds no arm, no plan and no holdback. Once the attention
-- winner offers run, woke_ref and event_refs show the offers Orion was given, which want_ledger shows already.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.prime_thought_attention TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.prime_thought_attention FROM orion_readonly;
