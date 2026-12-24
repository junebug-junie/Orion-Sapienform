-- Four services read which reply Juniper was shown (issues #5656, #5664): orion-thought when it lists Orion's open promises,
-- orion-sql-writer when it settles one, and orion-mind and orion-durable-runs when Prime takes a promise on
-- (orion/prime/intention_sources/turn_promise.py). A promise in a reply she was shown counts even if the save was lost
-- (orion/grammar/promise_acts.py unsaved_reply_sql). All four already read chat_history_log, which holds the same words.
-- Without the grant orion-thought shows no open promises and orion-sql-writer grades a promise as if its reply was saved
-- (both log it), and orion-mind and orion-durable-runs are refused when they read a promise Prime would take on.
-- The same grants are in the registry (config/integration/postgres_table_writers.yaml) and the four role files
-- (2026-12-11_create_role_*.sql). The pull on the primary checkout applies the registry's grants by itself
-- (scripts/apply_service_grants.py: a merge is the yes). This file is for when that step was skipped or failed.
-- Not a migration. Idempotent. Apply BEFORE deploying the four services:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-23_grant_services_chat_turn_path_shown.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.chat_turn_path TO orion_thought, orion_sql_writer, orion_mind, orion_durable_runs;
COMMIT;
-- Undo: REVOKE SELECT ON public.chat_turn_path FROM orion_thought, orion_sql_writer, orion_mind, orion_durable_runs;
