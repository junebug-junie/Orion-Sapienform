-- Two services read which reply Juniper was shown (issues #5656, #5664): orion-thought when it lists Orion's open promises,
-- and orion-sql-writer when it settles one. A promise in a reply she was shown counts even if the save was lost
-- (orion/grammar/promise_acts.py unsaved_reply_sql). Both already read chat_history_log, which holds the same words.
-- Without the grant neither service crashes: orion-thought shows no open promises, and orion-sql-writer grades a promise
-- as if its reply was saved. Both log it.
-- The same grants are in the two role files (2026-12-11_create_role_orion_thought.sql, ..._orion_sql_writer.sql). Do not
-- re-run those: they reset the password (issue #5055).
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES. Apply AFTER
-- services/orion-sql-db/manual_migration_chat_turn_path_v3.sql, and BEFORE deploying orion-thought and orion-sql-writer:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-23_grant_services_chat_turn_path_shown.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.chat_turn_path TO orion_thought, orion_sql_writer;
COMMIT;
-- Undo: REVOKE SELECT ON public.chat_turn_path FROM orion_thought, orion_sql_writer;
