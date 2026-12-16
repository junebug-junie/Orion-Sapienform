-- Let Orion read when Prime was present and how active, and how long a surprise waited (issue #5156).
-- WAITS FOR JUNIPER'S YES. Not a migration. Idempotent. Apply after manual_migration_prime_presence_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_prime_presence.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file: the three tables hold times, fixed words and the ids of thoughts, turns
-- and surprises. No arm, no holdback, no plan. switched_why is what Juniper
-- typed for Orion to read when turning Prime off. Orion can already read the rows those ids name.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.prime_presence_event TO orion_readonly;
GRANT SELECT ON public.prime_presence_switch TO orion_readonly;
GRANT SELECT ON public.prime_surprise_read TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.prime_presence_event, public.prime_presence_switch, public.prime_surprise_read FROM orion_readonly;
