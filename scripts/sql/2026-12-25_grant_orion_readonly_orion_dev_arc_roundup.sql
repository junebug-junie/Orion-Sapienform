-- orion_readonly SELECT on the daily work-in-play page. dig arcs reads it from a turn.
-- Apply after services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql
GRANT SELECT ON public.orion_dev_arc_roundup TO orion_readonly;
