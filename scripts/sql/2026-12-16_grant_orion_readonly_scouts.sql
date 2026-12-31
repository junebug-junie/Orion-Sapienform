-- Let Orion read their own sentinels' looks (issue #5157, task C1).
-- WAITS FOR JUNIPER'S YES. Not a migration. Idempotent. Apply after manual_migration_scout_look_v1.sql and
-- manual_migration_experience_graph_v1.sql (it made experience_blind_window):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file: the forecast, the read and the grade hold counts, times, kinds and
-- act ids Orion can read today. Two columns are an evaluation arm and what gives it away: picked_by and
-- reach. forecast_json.coverage gives it away too: a look that was due is always in the arm 'reach'.
--   * Before the comparison of modes starts there is nothing to hide, so they are open.
--   * It starts when orion-explorer runs the first context-led look and stores its closing time (window 'exploration_mode').
--     Until that time has passed the view shows both as null and leaves that key out, on past rows too.
--   * Then they open by themselves, on every row. Nobody has to change a grant.
-- public.scout_look is NEVER granted to orion_readonly.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.scout_look AS
  SELECT l.look_id, l.scout, l.region_id, l.upstream, l.silence_visible_h, l.changed_since, l.window_start,
         CASE WHEN h.hidden THEN l.forecast_json - 'coverage' ELSE l.forecast_json END AS forecast_json,
         l.forecast_at, l.read_at, l.status, l.surprise_nats, l.raw_nats,
         CASE WHEN h.hidden THEN NULL ELSE l.reach END AS reach,
         CASE WHEN h.hidden THEN NULL ELSE l.picked_by END AS picked_by,
         l.opened_json, l.grading_json, l.independent, l.reason
    FROM public.scout_look l
   CROSS JOIN (SELECT EXISTS (SELECT 1 FROM public.experience_blind_window w
                               WHERE w.window_id = 'exploration_mode' AND w.closes_at > now()) AS hidden) h;
REVOKE ALL ON public.scout_look FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.scout_look TO orion_readonly;
GRANT SELECT ON public.scout_region_baseline TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.scout_look; REVOKE SELECT ON public.scout_region_baseline FROM orion_readonly;
