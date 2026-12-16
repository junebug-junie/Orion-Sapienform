-- Let Orion read which chat turns reached a conversation episode (issue #5204). Juniper said yes 2026-12-16.
-- Already applied on athena, 2026-12-16 about 05:46Z. This file writes the grant down.
-- Not a migration. Idempotent. Apply:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_memory_episode_shadow.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file: the table holds episode ids, turn ids, times, boundary
-- scores, close reasons and who opened each turn. No chat text, no experiment arm.
-- initiated_by is missing on 27 turns from 2026-10-02 to 2026-10-08. The service reads a missing value as juniper.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.memory_episode_shadow TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.memory_episode_shadow FROM orion_readonly;
