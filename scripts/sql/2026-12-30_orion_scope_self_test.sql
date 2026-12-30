-- Two read views for Orion's tests on their own mind
-- (docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md, issue #3291).
-- NEEDS JUNIPER'S YES before it is applied: orion_scope.orion_self_test_draw reads a table that holds a blind column
-- (orion/blind_registry.py orion_self_test). Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_self_test_v1.sql and BEFORE the merge: the registry of table writers
-- lists both views as reads of orion-hub, so Hub does not deploy without them.
--
-- orion_scope.orion_self_test: every test, always. What is left out, what Orion expects, the dates, and the answer once there is one.
-- orion_scope.orion_self_test_draw: which run drew what, once EVERY test that run drew for has ended. One start draws for two tests
--   at once, so a row of an ended test can still tell about the open one: "lost its notes" also says "kept its feed".
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.orion_self_test AS
  SELECT t.test_id, t.left_out, t.expects, t.because, t.added_by, t.created_at, t.started_at, t.ends_at, t.ended_at, t.stopped_by, t.answer
    FROM public.orion_self_test t;
COMMENT ON VIEW orion_scope.orion_self_test IS 'Tests on your own mind: what some runs go without, which way you expect novelty to move, and the answer once a test has ended. Which run drew what is hidden until then.';
CREATE OR REPLACE VIEW orion_scope.orion_self_test_draw AS
  SELECT d.run_id, d.drawn_at, d.stratum, d.block, d.place, d.sections, d.tests, d.lost
    FROM public.orion_self_test_draw d
   WHERE (SELECT count(*) FROM public.orion_self_test t WHERE t.test_id = ANY (d.tests) AND t.ended_at IS NOT NULL) = cardinality(d.tests);
COMMENT ON VIEW orion_scope.orion_self_test_draw IS 'Which of your runs went without something, for tests that have ended. lost is empty for a usual run.';
REVOKE ALL ON public.orion_self_test_draw FROM orion_readonly;
REVOKE ALL ON public.orion_self_test FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.orion_self_test, orion_scope.orion_self_test_draw TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.orion_self_test_draw, orion_scope.orion_self_test; and take both out of SCOPED_VIEWS, the registry of
-- table writers and the orion_hub role file. With the registry line left in, Hub does not deploy.
