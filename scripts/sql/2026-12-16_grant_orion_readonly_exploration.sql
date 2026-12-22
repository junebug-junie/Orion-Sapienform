-- Let Orion read what the explorers did and found (issue #5157, tasks C7 and C12).
-- WAITS FOR JUNIPER'S YES. Not a migration. Idempotent. Apply after manual_migration_exploration_v1.sql and
-- manual_migration_experience_graph_v1.sql (it made experience_blind_window):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_exploration.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file: these tables hold refs, counts, times and database seconds. The refs point
-- at records Orion can read today. Explorers read as orion_readonly, so a blind column can not reach a step or a finding. A
-- sentinel's hidden columns (scout_look.picked_by, reach) are not read into them.
-- One column is an evaluation arm: exploration_work.mode.
--   * Before the comparison of modes starts there is nothing to hide, so it is open.
--   * It starts when the first context-led look runs; its closing time is stored before that look (window 'exploration_mode').
--     Until that time has passed the view shows mode as null, on past rows too. The routes of orion-explorer do the same.
--   * Then it opens by itself, on every row. Nobody has to change a grant.
-- public.exploration_work is NEVER granted to orion_readonly.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.exploration_work AS
  SELECT e.work_id, e.kind, e.chain_id, e.parent_id, e.domain, e.start_ref,
         CASE WHEN h.hidden THEN NULL ELSE e.mode END AS mode, e.depth, e.why, e.asked_by, e.limits_json, e.state, e.reason,
         e.waiting_on, e.waited_seconds, e.db_seconds, e.pick_seconds, e.wall_seconds, e.steps_json, e.opened_refs,
         e.result_json, e.requested_at, e.admitted_at, e.started_at, e.finished_at
    FROM public.exploration_work e
   CROSS JOIN (SELECT EXISTS (SELECT 1 FROM public.experience_blind_window w
                               WHERE w.window_id = 'exploration_mode' AND w.closes_at > now()) AS hidden) h;
REVOKE ALL ON public.exploration_work FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.exploration_work TO orion_readonly;
GRANT SELECT ON public.work_chain TO orion_readonly;
GRANT SELECT ON public.exploration_finding TO orion_readonly;
GRANT SELECT ON public.link_candidate TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.exploration_work; REVOKE SELECT ON public.work_chain, public.exploration_finding, public.link_candidate
--   FROM orion_readonly;
