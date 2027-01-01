-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_orion_want_draw_v1.sql
-- DESTRUCTIVE: removes the record of which wants were drawn. Run it only with Juniper's yes, and after the code that reads it is gone:
-- without the table orion-durable-runs can not give Prime the list of wants.
BEGIN;
DROP TABLE IF EXISTS orion_want_draw;
COMMIT;
