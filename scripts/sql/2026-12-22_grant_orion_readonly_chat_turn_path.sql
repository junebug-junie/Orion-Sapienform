-- Let Orion read which path answered a chat message (PR #5691, issue #5683).
-- Named columns only: the message id, the path, the session, and three times. No message text is in this table.
-- session_id is open because Orion already reads it on chat_history_log for the same id; hiding it here hid nothing.
-- Any column added later stays closed until reviewed.
-- Not an experiment table: checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py.
--
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_chat_turn_path_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_chat_turn_path.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- Not in that script's GRANT_FILES until applied: adding it earlier makes the next deploy fail grant_missing.
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.chat_turn_path FROM orion_readonly;
GRANT SELECT (chat_correlation_id, path, session_id, claimed_at, first_turn_at, taken_live_at)
  ON public.chat_turn_path TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.chat_turn_path FROM orion_readonly;
