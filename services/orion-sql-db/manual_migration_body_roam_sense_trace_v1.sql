-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- What the body car's own sensors read during a roam: one new column on embodied_roam_segment.
--
-- sense_trace rows are [t_ms, dist_cm, line_left, line_middle, line_right, acc_x_mg, acc_y_mg, acc_z_mg, turn_x_dps,
-- turn_y_dps, turn_z_dps, volt_raw], every reading, about 15 a second. null: not read. dist_cm -1: nothing within 2 m. volt_raw is the
-- battery divider's raw reading, not volts. '[]': the car's firmware is older than v2.2, or the row is older than
-- this column. Writer: orion-sql-writer (app/body_roam_persist.py) from orion:physical_body:roam:segment.
-- No driving rule reads it yet.
--
-- Apply AFTER manual_migration_body_roam_v1.sql and BEFORE the new orion-sql-writer starts: its insert names the column.
-- Apply (the post-pull rebuild applies it by itself: additive DDL only):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_body_roam_sense_trace_v1.sql
-- orion_readonly: scripts/sql/2026-12-27_grant_orion_readonly_body_roam_sense_trace.sql.
-- Undo (drops the stored readings, Juniper approval only):
--   ALTER TABLE embodied_roam_segment DROP COLUMN sense_trace;

ALTER TABLE embodied_roam_segment
    ADD COLUMN IF NOT EXISTS sense_trace jsonb NOT NULL DEFAULT '[]'::jsonb;
