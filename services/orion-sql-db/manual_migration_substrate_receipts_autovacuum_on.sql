-- ORION-MIGRATION-REQUIRED-BY: none storage settings only, no service reads them
--
-- Autovacuum back on for substrate_reduction_receipts, with a flat trigger of 50,000 dead rows.
--
-- WHY IT WAS OFF, AND WHY IT IS ON AGAIN
-- manual_migration_substrate_receipts_autovacuum_guard.sql switched it off after the June 2026 host freeze and left the
-- job to receipt_pruner's own VACUUM. That VACUUM stopped working at some point: only the table's owner may run one, and
-- orion-substrate-runtime logs in as its own role. The last vacuum was 2026-12-19. By 2026-12-31 the table held about
-- 20,000 live rows and 8.56 million dead ones in 8.7 GB. One VACUUM by hand cleared them in 50 minutes, on Juniper's yes.
-- Postgres memory was 10.8 of its 16 GB limit just after it. The usual cost limits (200 per 2 ms) stay as they are.
--
-- WHY 50,000 AND NO PERCENTAGE
-- First tried on live, 2026-12-31 05:21 UTC: scale 0.05 + 3,000, as on the sibling tables. With 20,000 live rows that
-- fires at about 4,000 dead rows, and it ran up to once a minute (46 runs in the first 3 hours). Two reasons:
--   * A few thousand dead rows that an older snapshot can still see cannot be cleared. Seen at 7,358, unchanged over
--     several runs: above the trigger, so the next minute started another run that could not clear them either.
--   * ANALYZE counts dead rows on 30,000 sampled pages and scales up to all 1.1 million, so one row becomes 37. It
--     reported 123,814 and 126,899 dead rows minutes apart, far more than were deleted in that time.
-- Each run may also read six indexes, 1.9 GB together, on a disk that is already busy. The pruner deletes about 500 rows
-- a minute, so 50,000 is a run every hour and a half or so, and about 50 MB of dead rows in between. The ANALYZE overshoot
-- can still start an extra run now and then.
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
