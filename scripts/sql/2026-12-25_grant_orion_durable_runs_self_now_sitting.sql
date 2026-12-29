-- orion-durable-runs' login (orion_durable_runs) reads which answers to "Who am I now?" were told as a story, so that Understanding is
-- never shown an older audit as who Orion is (orion/understanding/self_context.py, STORY_SQL). Read only. Without it the picture is
-- made without Orion's words, and the run's last event says `unread`.
-- The same line is in scripts/sql/2026-12-11_create_role_orion_durable_runs.sql, which also resets the password; this file is the
-- small one to apply to a role that already exists. Not a migration. Idempotent. Juniper's yes to the deploy covers it: the pull
-- after the merge applies the same right by itself (PR #5778).
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-25_grant_orion_durable_runs_self_now_sitting.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.self_now_sitting TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.self_now_sitting FROM orion_durable_runs;
