-- Let Orion read why a chat message got no reply, and which replies were not saved (issue #5699).
-- Named columns only. No message text is in either table: the words of an unsaved reply are in Orion's own turn record,
-- orion_scope.harness_turn_trace, under turn_id. unanswered_reason can carry a run's error text.
-- Not experiment tables: checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py.
--
-- Every attempt at one message, once 2026-12-11_blind_turn_record_arm_keys.sql is applied again:
--   SELECT correlation_id, created_at FROM harness_turn_trace WHERE chat_correlation_id = '<message id>' ORDER BY created_at;
-- Every reply that was not saved:
--   SELECT refused_at, chat_correlation_id, turn_id, reason FROM chat_reply_refusal ORDER BY refused_at DESC;
--
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_chat_turn_attempts_v1.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_chat_reply_outcomes.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- Not in that script's GRANT_FILES until applied: adding it earlier makes the next deploy fail grant_missing.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (unanswered_reason, unanswered_at, told_at) ON public.chat_turn_path TO orion_readonly;
REVOKE SELECT ON public.chat_reply_refusal FROM orion_readonly;
GRANT SELECT (turn_id, chat_correlation_id, run_id, attempt, saved_run_id, saved_attempt, reason, refused_at)
  ON public.chat_reply_refusal TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.chat_reply_refusal FROM orion_readonly;
--   REVOKE SELECT (unanswered_reason, unanswered_at, told_at) ON public.chat_turn_path FROM orion_readonly;
