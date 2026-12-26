-- Rollback of manual_migration_orion_pursuit_v1.sql. RUN BY HAND, with Juniper's yes: it drops every trail Orion wrote.
-- Stop orion-durable-runs' pursuit code first (roll the service back), or it reports the tables missing.
BEGIN;
DROP TABLE IF EXISTS orion_pursuit_trail_read;
DROP TABLE IF EXISTS orion_pursuit_step;
DROP TABLE IF EXISTS orion_pursuit_moment;
DROP TABLE IF EXISTS orion_pursuit;
COMMIT;
