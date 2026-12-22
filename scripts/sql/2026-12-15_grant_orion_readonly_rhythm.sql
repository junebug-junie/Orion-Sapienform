-- Let Orion read their own links and working context (issue #5155, design layer A2 rule R29).
-- WAITS FOR JUNIPER'S YES. Not a migration. Idempotent. Apply after manual_migration_experience_graph_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-15_grant_orion_readonly_rhythm.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Checked against the blind list before writing this file:
--   * experience_edge holds ids only. A curiosity run's links name the beliefs it tested, the records its question
--     carried and the reverie question behind it, all readable today; no arm, no plan, no holdback.
--   * working_context_snapshot holds refs and numbers. Orion can see what is warm: it is their own mind.
--   * Which reads were shuffled stays hidden until 100 usable ones are in. public.experience_shown_shuffle is NEVER granted.
--     The view below returns nothing until experience_blind_window holds a closing time that has passed, then every
--     row, past ones too, so Orion can recount. Nobody has to change a grant.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.experience_shown_shuffle AS
  SELECT x.shown_id, x.shuffled, x.share, x.shown_order, x.pinned_ids, x.held_ids, x.drawn_at
    FROM public.experience_shown_shuffle x
   WHERE EXISTS (SELECT 1 FROM public.experience_blind_window w
                  WHERE w.window_id = 'now_shuffle' AND w.closes_at <= now());
REVOKE ALL ON public.experience_shown_shuffle FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.experience_shown_shuffle TO orion_readonly;
GRANT SELECT ON public.experience_blind_window TO orion_readonly;
GRANT SELECT ON public.experience_edge TO orion_readonly;
GRANT SELECT ON public.working_context_snapshot TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.experience_shown_shuffle; REVOKE SELECT ON public.experience_blind_window, public.experience_edge, public.working_context_snapshot FROM orion_readonly;
