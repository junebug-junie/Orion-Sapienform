-- SELECT for Orion on the idea shelf and the choice record (issue #5380).
-- Juniper said yes on 2026-12-18. Not a migration. GRANT is not on the post-pull auto-apply list.
-- Idempotent. Hand-applied from the host:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-18_grant_orion_readonly_project_shelf.sql
--
-- Same shape as orion_project (scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql):
-- the whole table, not a view. Dig selects every column by name. A column added later
-- is readable too, until a later grant file narrows it.
--
-- orion_project_idea: idea_id, title, why, from_want_id, created_at, created_corr,
--   first_step, done_when, stop_when, needs_hecate, started_project_id, card_corr, started_corr.
--   why is Orion's own reason for the idea. No prompt text is stored here.
-- orion_project_choice: choice_id, shown_full, shown_title, rank_order, unranked, pick, reason,
--   correlation_id, started_by, created_at, changed.
--   reason is why that turn picked what it picked.
--
-- Writes stay refused. Prime and Hub do not use orion_readonly for these tables.

REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER ON public.orion_project_idea FROM orion_readonly;
GRANT SELECT ON public.orion_project_idea TO orion_readonly;

REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER ON public.orion_project_choice FROM orion_readonly;
GRANT SELECT ON public.orion_project_choice TO orion_readonly;
