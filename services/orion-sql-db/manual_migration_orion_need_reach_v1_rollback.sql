-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_orion_need_reach_v1.sql
-- DESTRUCTIVE: removes every need that reached for a want, and which needs Orion said each want is for. Run it only with Juniper's yes.
-- What Orion named is their word: read it out first (SELECT want_id, serves, from_need FROM orion_want_event WHERE serves <> '{}' OR from_need IS NOT NULL).
-- Roll the services back first: orion-sql-writer, orion-hub and orion-durable-runs read these columns and this table.
BEGIN;
DROP TABLE IF EXISTS orion_need_reach;
ALTER TABLE orion_want_event DROP COLUMN IF EXISTS serves, DROP COLUMN IF EXISTS from_need;
COMMIT;
