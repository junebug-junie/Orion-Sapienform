-- Rollback of manual_migration_orion_pursuit_turn_v1.sql. Set ORION_PURSUIT_ENABLED=false first. It drops the record of which turns came due and
-- what held them; the trails are in the other tables and stay. Juniper's yes first.
DROP TABLE IF EXISTS orion_pursuit_turn;
