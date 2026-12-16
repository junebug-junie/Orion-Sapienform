-- WAITING FOR JUNIPER'S YES (issue #5273). Hand-applied: GRANT is not on the post-pull auto-apply allowlist.
-- orion_readonly SELECT on Orion's project ideas. Every `dig project idea|ideas|scope|open` reads this table from a
-- turn. Until it is applied those four commands refuse and name this file; list, steps, pause, resume and close work.
-- Apply after services/orion-sql-db/manual_migration_orion_project_v6.sql:
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-16_grant_orion_readonly_orion_project_idea.sql
GRANT SELECT ON public.orion_project_idea TO orion_readonly;
