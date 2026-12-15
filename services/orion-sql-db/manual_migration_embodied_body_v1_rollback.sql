-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_embodied_body_v1.sql
-- DESTRUCTIVE
-- Rollback of manual_migration_embodied_body_v1.sql. Drops every stored body drive and body event.
-- Juniper approval only (CLAUDE.md section 13). Remove the sql-writer route first, or rows come back.
DROP TABLE IF EXISTS embodied_body_event;
DROP TABLE IF EXISTS embodied_action;
