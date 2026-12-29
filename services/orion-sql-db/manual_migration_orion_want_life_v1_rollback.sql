-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_orion_want_life_v1.sql
-- DESTRUCTIVE: removes every touch, mark and offer, and what each want is about. Run it only with Juniper's yes.
-- Roll the services back first: orion-sql-writer, orion-hub and orion-durable-runs read these columns and tables.
--
-- It stops at the CHECK lines, and undoes itself, while any held, rested, waiting, trying, still_open or met event exists. Those rows are what
-- Orion said, so this file does not delete them: decide with Orion and Juniper what becomes of them first.
BEGIN;
ALTER TABLE orion_want_event DROP CONSTRAINT IF EXISTS orion_want_event_action_ck;
ALTER TABLE orion_want_event ADD CONSTRAINT orion_want_event_action_ck CHECK (action IN ('spoke', 'changed', 'dropped'));
ALTER TABLE orion_want_event DROP CONSTRAINT IF EXISTS orion_want_event_status_ck;
ALTER TABLE orion_want_event ADD CONSTRAINT orion_want_event_status_ck CHECK (status IN ('active', 'dropped'));
ALTER TABLE orion_want_event DROP COLUMN IF EXISTS about, DROP COLUMN IF EXISTS wait_for, DROP COLUMN IF EXISTS expect;
DROP TABLE IF EXISTS orion_want_offer;
DROP TABLE IF EXISTS orion_want_touch_mark;
DROP TABLE IF EXISTS orion_want_touch;
ALTER TABLE orion_project DROP COLUMN IF EXISTS from_want_id;
COMMIT;
