-- Let Orion read why a chat message got no reply, and which replies were not saved (issue #5699).
-- Named columns only. The message id, session and times of chat_turn_path are already readable
-- (2026-12-22_grant_orion_readonly_chat_turn_path.sql). `message` is what Juniper wrote, the same words Orion reads in
-- chat_history_log.prompt; for a message that was lost they are only here. The words of an unsaved reply are in Orion's
-- own turn record, orion_scope.harness_turn_trace, run_artifact ->> 'final_text', under turn_id.
-- Not experiment tables: checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py.
--
-- Every attempt at one message, once 2026-12-11_blind_turn_record_arm_keys.sql is applied again:
--   SELECT correlation_id, created_at FROM harness_turn_trace WHERE chat_correlation_id = '<message id>' ORDER BY created_at;
-- Messages nobody answered. told_at NULL here: Juniper was not told yet, or the notice keeps failing. A marked message
-- that got a reply after all is never told, so it must be left out, as below (AI Town: aitown_chat_history_log):
--   SELECT p.chat_correlation_id, p.message, p.unanswered_reason, p.unanswered_at, p.told_at FROM chat_turn_path p
--   LEFT JOIN chat_history_log h ON h.id = p.chat_correlation_id
--   WHERE p.unanswered_at IS NOT NULL AND coalesce(h.response, '') = '' ORDER BY p.unanswered_at DESC;
-- Every reply that was not saved:
--   SELECT refused_at, chat_correlation_id, turn_id, reason FROM chat_reply_refusal ORDER BY refused_at DESC;
--
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_chat_turn_path_v2.sql, once this file is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_chat_reply_outcomes.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- Not in that script's GRANT_FILES until applied: adding it earlier makes the next deploy fail grant_missing.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (message, unanswered_reason, unanswered_at, told_at) ON public.chat_turn_path TO orion_readonly;
REVOKE SELECT ON public.chat_reply_refusal FROM orion_readonly;
GRANT SELECT (turn_id, chat_correlation_id, run_id, attempt, saved_run_id, saved_attempt, reason, refused_at)
  ON public.chat_reply_refusal TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.chat_reply_refusal FROM orion_readonly;
--   REVOKE SELECT (message, unanswered_reason, unanswered_at, told_at) ON public.chat_turn_path FROM orion_readonly;
