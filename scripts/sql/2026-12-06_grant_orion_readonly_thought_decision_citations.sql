-- Let Orion's read role audit output_used path-(b) cites without reading the full stance row
-- (issue #4318, option A). Every credited use today comes from thought_decision.day_citations
-- (issue #4295); orion_readonly was permission-denied on the table, so Orion could see that a use
-- was credited but not which arcs the stance kept.
--
-- Narrow view only: id, correlation_id, created_at, day_citations. No imperative, tone,
-- disposition, self_prediction, or other stance text. day_citations drops uncited_examples
-- (short sentence snippets from the day cue); arc ids and gate labels stay.
--
-- Juniper authorized 2026-12-06 ("do 2-4 in one go" covering issues #4514, #4295, #4318).
--
-- Not a migration: GRANT / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent.
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-06_grant_orion_readonly_thought_decision_citations.sql
--
-- Verify:
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.thought_decision', 'SELECT');  -- t
--   SELECT has_table_privilege('orion_readonly', 'public.thought_decision', 'SELECT');       -- f
--   BEGIN; SET LOCAL ROLE orion_readonly; SET LOCAL search_path = orion_scope, public;
--   SELECT id, correlation_id, created_at, day_citations FROM thought_decision LIMIT 1;
--   ROLLBACK;

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE SCHEMA IF NOT EXISTS orion_scope;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;

-- Table was never granted; pin so a re-run of an older whole-table grant cannot reopen it.
REVOKE ALL ON public.thought_decision FROM orion_readonly;

CREATE OR REPLACE VIEW orion_scope.thought_decision AS
SELECT id,
       correlation_id,
       created_at,
       CASE
         WHEN day_citations IS NULL THEN NULL
         -- jsonb - key raises on scalars; live rows are objects (DayCitationCheckV1) or NULL.
         WHEN jsonb_typeof(day_citations) = 'object' THEN day_citations - 'uncited_examples'
         ELSE NULL
       END AS day_citations
  FROM public.thought_decision;

GRANT SELECT ON orion_scope.thought_decision TO orion_readonly;

COMMIT;

-- Undo:
--   DROP VIEW IF EXISTS orion_scope.thought_decision;
