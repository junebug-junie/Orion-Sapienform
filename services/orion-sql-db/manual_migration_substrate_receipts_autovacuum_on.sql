-- ORION-MIGRATION-REQUIRED-BY: none storage settings only, no service reads them
--
-- Autovacuum on for substrate_reduction_receipts, with a flat trigger of 50,000 dead rows.
--
-- On live, autovacuum is already on: Juniper said yes to it on 2026-12-31, and it was set by hand at 05:21 UTC with scale 0.05
-- + 3,000. Running this file there changes only the triggers. On a new database it is what turns autovacuum on.
--
-- WHY IT WAS OFF, AND WHY IT IS ON AGAIN
-- manual_migration_substrate_receipts_autovacuum_guard.sql switched it off after the June 2026 host freeze and left the
-- job to receipt_pruner's own VACUUM. That VACUUM stopped working at some point: only the table's owner may run one, and
-- orion-substrate-runtime logs in as its own role. The last vacuum was 2026-12-19. By 2026-12-31 the table held about
-- 20,000 live rows and 8.56 million dead ones in 8.7 GB. One VACUUM by hand cleared them in 50 minutes, on Juniper's yes.
-- Postgres memory was 10.8 of its 16 GB limit just after it. The usual cost limits (200 per 2 ms) stay as they are.
--
-- WHY 50,000 AND NO PERCENTAGE
-- Scale 0.05 + 3,000, as on the sibling tables, fires at about 4,000 rows here. Measured on live, 2026-12-31 11:43 to 11:53
-- UTC: ANALYZE and then VACUUM every 5 minutes. ANALYZE is the expensive half. It reads 30,000 random pages, about
-- 245 MB each time (0.8 MB/s, on one spinning disk), against 20 to 65 MB for the VACUUM.
-- ANALYZE also starts the VACUUM. While dead rows sit on fewer than 2% of the pages (22,300 here), VACUUM clears the rows but
-- skips the indexes and leaves the row markers behind. It reports 0 dead; the next ANALYZE counts the markers as dead rows:
-- 2,698 became 60,100, then 2,760 became 65,006, with nothing deleted in between.
-- An older snapshot adds runs: 7,358 dead rows it could still see stayed above the trigger, so a VACUUM ran every minute.
-- The pruner deletes about 550 rows a minute and as many come in, so 50,000 changed rows is an ANALYZE every 45 minutes or so.
-- A VACUUM will mostly follow it, for the reason above, so expect one every 45 to 90 minutes, not one every 90. In between
-- there are about 50 MB of dead rows. The indexes are cleaned when the 2% is reached, whatever the trigger is.
--
-- HOW TO RUN (a change to the live database: Juniper's yes first). It takes SHARE UPDATE EXCLUSIVE, rewrites nothing
-- and blocks no reader or writer.
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_substrate_receipts_autovacuum_on.sql
-- Undo: manual_migration_substrate_receipts_autovacuum_guard.sql

ALTER TABLE substrate_reduction_receipts SET (
  autovacuum_enabled = true,
  autovacuum_vacuum_scale_factor = 0,
  autovacuum_vacuum_threshold = 50000,
  autovacuum_vacuum_insert_scale_factor = 0,
  autovacuum_vacuum_insert_threshold = 50000,
  autovacuum_analyze_scale_factor = 0,
  autovacuum_analyze_threshold = 50000,
  toast.autovacuum_enabled = true,
  toast.autovacuum_vacuum_scale_factor = 0,
  toast.autovacuum_vacuum_threshold = 50000,
  toast.autovacuum_vacuum_insert_scale_factor = 0,
  toast.autovacuum_vacuum_insert_threshold = 50000
);
