-- orion_readonly SELECT on Orion's wants (issue #4693). dig want / dig wants read it from a turn.
-- Apply after services/orion-sql-db/manual_migration_orion_want_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql
GRANT SELECT ON public.orion_want_event TO orion_readonly;
