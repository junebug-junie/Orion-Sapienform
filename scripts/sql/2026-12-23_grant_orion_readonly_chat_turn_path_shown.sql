-- Let Orion read which of their replies Juniper was shown, and why a message was closed (issues #5656, #5664).
-- Named columns only. shown_text is Orion's own reply, the same words as in chat_history_log.response; when the save was lost it is only
-- here. closed_reason is 'stopped' (she pressed Stop) or 'declined' (Orion chose not to answer).
-- Not an experiment table: checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py.
--
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_chat_turn_path_v3.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_chat_turn_path_shown.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- Not in that script's GRANT_FILES until applied: adding it earlier makes the next deploy fail grant_missing.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (shown_turn_id, shown_attempt, shown_text, shown_at, closed_at, closed_reason)
  ON public.chat_turn_path TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT (shown_turn_id, shown_attempt, shown_text, shown_at, closed_at, closed_reason) ON public.chat_turn_path FROM orion_readonly;
