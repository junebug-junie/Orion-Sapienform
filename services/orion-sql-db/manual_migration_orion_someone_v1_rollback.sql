-- Rollback of manual_migration_orion_someone_v1.sql. By hand and with Juniper's yes only: it deletes what Orion said about people.
-- Turning the feature off needs none of this: ORION_SOMEONE_ENABLED=false in orion-durable-runs, and the rows stay.
BEGIN;
DROP TABLE IF EXISTS person_join;
DROP TABLE IF EXISTS orion_someone_offer;
DROP TABLE IF EXISTS orion_someone_event;
DELETE FROM person_link WHERE person_id IN (SELECT person_id FROM person WHERE status = 'met') OR source_kind IN ('handle', 'login');
DELETE FROM person WHERE status = 'met';
ALTER TABLE person DROP COLUMN IF EXISTS kind;
ALTER TABLE person DROP COLUMN IF EXISTS opened_by;
ALTER TABLE person DROP COLUMN IF EXISTS opened_from;
ALTER TABLE person DROP COLUMN IF EXISTS said_name;
COMMIT;
