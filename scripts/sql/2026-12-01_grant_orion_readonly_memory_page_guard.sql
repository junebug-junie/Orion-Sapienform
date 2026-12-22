-- NOT APPLIED YET. Apply after services/orion-sql-db/manual_migration_memory_page_guard_v1.sql has created
-- the tables (and manual_migration_memory_page_veto_v1.sql for memory_page_veto). Asked for in Orion's review of PR #4105 (question 1): "can I read the drift state of my own pages?"
--
-- Let Orion's read-only role read the flattening guard's tables (issue #3553):
--   memory_page_fold_guard    -- one row per page version: flag names, anchor versions, and a detail of refs,
--                                sentence indexes and counts. No page text.
--   memory_page_review        -- one row each time Juniper reviews a page version: page id, version, time.
--   memory_page_fold_attempt  -- one row per real fold attempt: decision, error kinds, pin counts. No page text.
--   memory_page_veto          -- Juniper's vetoes on page sentences (#4112): the vetoed sentence, its cites, or
--                                the quote; Orion's fold already reads them into its prompt.
--   memory_page_fold_tick     -- the fold loop's heartbeat: page, Denver day, decision, first/last time, count.
-- The pages themselves (self_concept_history) are already Orion's own text.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-01_grant_orion_readonly_memory_page_guard.sql

BEGIN;

GRANT SELECT ON public.memory_page_fold_guard TO orion_readonly;
GRANT SELECT ON public.memory_page_review TO orion_readonly;
GRANT SELECT ON public.memory_page_fold_attempt TO orion_readonly;
GRANT SELECT ON public.memory_page_veto TO orion_readonly;
GRANT SELECT ON public.memory_page_fold_tick TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.memory_page_fold_guard, public.memory_page_review, public.memory_page_fold_attempt,
--     public.memory_page_fold_tick, public.memory_page_veto FROM orion_readonly;
--
-- Verify (every row must read true):
--   SELECT t, has_table_privilege('orion_readonly', 'public.' || t, 'SELECT')
--   FROM unnest(ARRAY['memory_page_fold_guard', 'memory_page_review', 'memory_page_fold_attempt',
--                     'memory_page_fold_tick', 'memory_page_veto']) t;
