-- Two read views for Orion's tests on their own mind
-- (docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md, issue #3291).
-- NEEDS JUNIPER'S YES before it is applied: orion_scope.orion_self_test_draw reads a table that holds blind columns
-- (orion/blind_registry.py orion_self_test). Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_self_test_v1.sql and BEFORE the merge: the registry of table writers
-- lists both views as reads of orion-hub, so Hub does not deploy without them.
--
-- orion_scope.orion_self_test: every test, always. What is left out, how often, what Orion expects, the dates, and the answer once
--   there is one.
-- orion_scope.orion_self_test_draw: which run drew what, once the test has ended. Whether a feed was shuffled is not stored
--   there: that belongs to another draw, with its own closing time.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.orion_self_test AS
  SELECT t.test_id, t.left_out, t.losses, t.expects, t.because, t.added_by, t.created_at, t.yes_at, t.started_at, t.ends_at, t.ended_at,
         t.stopped_by, t.answer, t.told_run, t.size_sd, t.size_at, t.blind_check
    FROM public.orion_self_test t;
COMMENT ON VIEW orion_scope.orion_self_test IS 'Tests on your own mind: what some runs go without, how many of each eight, which way you expect novelty to move, and the answer once a test has ended. Which run drew what is hidden until then. The runs no test may touch are listed in orion/self_tests/never_touch.py.';
-- A reader's own filter must not run on rows this view hides: an error, or the row counts of EXPLAIN ANALYZE, would tell a draw.
-- security_barrier stops only the error. OFFSET 0 keeps the filter outside, which stops both (orion/self_tests/tests/test_store_pg.py).
CREATE OR REPLACE VIEW orion_scope.orion_self_test_draw WITH (security_barrier) AS
  SELECT s.* FROM (
    SELECT d.run_id, d.test_id, d.nth, d.drawn_at, d.kind, d.block, d.place, d.lost, d.pinned_left_out, d.elsewhere,
           d.says_missing, d.feed
      FROM public.orion_self_test_draw d
      JOIN public.orion_self_test t ON t.test_id = d.test_id AND t.ended_at IS NOT NULL
    OFFSET 0) s;
COMMENT ON VIEW orion_scope.orion_self_test_draw IS 'Which of your runs went without the feed, for tests that have ended.';
REVOKE ALL ON public.orion_self_test_draw FROM orion_readonly;
REVOKE ALL ON public.orion_self_test FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.orion_self_test, orion_scope.orion_self_test_draw TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.orion_self_test_draw, orion_scope.orion_self_test; and take both out of SCOPED_VIEWS, the registry of
-- table writers and the orion_hub role file. With the registry line left in, Hub does not deploy.
