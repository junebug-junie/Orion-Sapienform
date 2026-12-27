-- Fix for the roam decision lane: orion_sql_writer upserts each planner decision with
--   INSERT INTO body_roam_decision ... ON CONFLICT (decision_id) DO NOTHING
-- and every ON CONFLICT form requires SELECT on the conflict-target columns. The role script
-- (2026-12-11_create_role_orion_sql_writer.sql) granted only INSERT, so every decision write died
-- with "permission denied for table body_roam_decision" (roam-886e5ffd764b4a8d, 2026-12-26: places
-- and segments stored, 0 decisions; 24 refused writes in orion-athena-sql-writer logs). Not a migration. Idempotent.
-- WAITS FOR JUNIPER. Apply against the live DB, then no restart is needed: the next decision the
-- planner publishes lands. The second grant lets Orion read his own decision trail.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.body_roam_decision TO orion_sql_writer;
GRANT SELECT ON public.body_roam_decision TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.body_roam_decision FROM orion_sql_writer, orion_readonly;
-- Verify: select has_table_privilege('orion_sql_writer','body_roam_decision','select');  -- expect t
