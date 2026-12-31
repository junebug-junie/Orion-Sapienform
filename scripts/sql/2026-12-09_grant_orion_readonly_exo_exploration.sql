-- Let Orion's read-only role read orion-exo-exploration's four tables (PR #4838, Orion's review point 8).
--
-- Why: D1 patch 2 moves exo-exploration off the superuser onto its own role, orion_exo_exploration. After
-- that only postgres and the service itself could read the crawl output. Orion asked how a broken limited
-- role would become visible to Orion and not only to an operator. With SELECT here, Orion can read
-- exo_exploration_crawl_runs directly: a crawl run that stops appearing (or a status that stays 'running')
-- after a deploy is the visible sign that the role swap broke writes. The service's /readyz also reports
-- any missing table privilege by name (services/orion-exo-exploration/app/routers/health.py).
--
-- Issue #4794 is about read-only SERVICES not sharing orion_readonly. It does not stop Orion's own read role
-- from reading a table; access stays a per-table allowlist (scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql).
--
-- Privacy / blind arms: KSL classifieds listings are public world data (titles, prices, URLs), plus Orion's
-- own interest rules and crawl bookkeeping. No experiment arm, no arm-shaped column or jsonb key
-- (interest_reasons holds the literal rule text that fired; categories_crawled holds category URLs).
-- Checked against app/storage/ddl.py 2026-12-09.
--
-- Apply with the deploy of PR #4838 (one line, from the primary checkout root):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_exo_exploration.sql

BEGIN;

GRANT SELECT ON public.exo_exploration_crawl_runs TO orion_readonly;
GRANT SELECT ON public.exo_exploration_interest_rules TO orion_readonly;
GRANT SELECT ON public.exo_exploration_listings_current TO orion_readonly;
GRANT SELECT ON public.exo_exploration_listings_observed TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.exo_exploration_crawl_runs, public.exo_exploration_interest_rules,
--     public.exo_exploration_listings_current, public.exo_exploration_listings_observed FROM orion_readonly;
-- Verify (expect t, f):
--   SELECT has_table_privilege('orion_readonly', 'public.exo_exploration_crawl_runs', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.exo_exploration_crawl_runs', 'INSERT');
