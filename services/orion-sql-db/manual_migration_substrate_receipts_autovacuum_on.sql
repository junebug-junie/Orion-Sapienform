-- ORION-MIGRATION-REQUIRED-BY: none storage settings only, no service reads them
--
-- Autovacuum on for substrate_reduction_receipts, with flat triggers: VACUUM at 50,000 dead rows, ANALYZE at
-- 200,000 changed rows.
--
-- On live, autovacuum is already on: Juniper said yes to it on 2026-12-31, and it was set by hand at 05:21 UTC with scale 0.05
-- + 3,000. Running this file there changes only the triggers and the logging. On a new database it is what turns autovacuum on.
--
-- WHY IT WAS OFF, AND WHY IT IS ON AGAIN
-- manual_migration_substrate_receipts_autovacuum_guard.sql switched it off after the June 2026 host freeze and left the
-- job to receipt_pruner's own VACUUM. That VACUUM stopped working at some point: only the table's owner may run one, and
-- orion-substrate-runtime logs in as its own role. The last vacuum was 2026-12-19. By 2026-12-31 the table held about
-- 20,000 live rows and 8.56 million dead ones in 8.7 GB. One VACUUM by hand cleared them in 50 minutes, on Juniper's yes.
-- Postgres memory was 10.8 of its 16 GB limit just after it. The usual cost limits (200 per 2 ms) stay as they are.
--
-- WHY FLAT NUMBERS, 50,000 AND 200,000
-- Scale 0.05 + 3,000, as on the sibling tables, fires at about 4,000 rows here. Measured on live, 2026-12-31 11:43 to 11:53
-- UTC: ANALYZE and then VACUUM every 5 minutes. ANALYZE is the expensive half. It reads 30,000 random pages, about 245 MB
-- each time (0.8 MB/s, on one spinning disk), against 20 to 65 MB for the VACUUM.
-- ANALYZE also starts the VACUUM. While dead rows sit on fewer than 2% of the pages (22,300 here), VACUUM clears the rows but
-- skips the indexes and leaves the row markers behind. It reports 0 dead; the next ANALYZE counts the markers as dead rows:
-- 2,698 became 60,100, then 2,760 became 65,006, with nothing deleted in between. By 14:30 UTC it read 135,103.
-- So the two get different numbers. About 500 rows a minute are deleted and as many come in.
--   VACUUM at 50,000: one about every 90 minutes. Between two ANALYZEs that count is real deletes, not markers.
--   ANALYZE at 200,000 changed rows: one about every 3 hours. That counter is always real. One extra VACUUM may follow each,
--   because of the markers. Nothing here needs fresher statistics: the rows turn over in about 40 minutes, so they are out
--   of date at any pace, the readers go through the indexes either way, and VACUUM keeps the row count up to date.
-- The indexes are cleaned when the 2% is reached, whatever the triggers are.
--
-- THE NIGHTLY BACKUP
-- pg_dumpall holds one old view of the table from 12:00 UTC, for 2 hours or more. No VACUUM can clear rows deleted after that,
-- so they stay above the trigger and a VACUUM runs every minute until the dump ends. With scale 0.05 + 3,000 that was 93 runs
-- on 2026-12-31. The rows held back passed 50,000 at 13:44 UTC and were 60,149 at the end, so with 50,000 expect it only near
-- the end of the dump. Any other long query does the same: 7,358 rows were held at 08:22 UTC, when no dump ran.
--
-- WHAT TO COUNT AFTERWARDS
-- log_autovacuum_min_duration = 0 writes one line for each run on this table to the Postgres log. "tuples: N removed, M remain,
-- K are dead but not yet removable" tells a run that cleared something from one that could not. autovacuum_count cannot.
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
  autovacuum_analyze_threshold = 200000,
  log_autovacuum_min_duration = 0,
  toast.autovacuum_enabled = true,
  toast.autovacuum_vacuum_scale_factor = 0,
  toast.autovacuum_vacuum_threshold = 50000,
  toast.autovacuum_vacuum_insert_scale_factor = 0,
  toast.autovacuum_vacuum_insert_threshold = 50000
);
