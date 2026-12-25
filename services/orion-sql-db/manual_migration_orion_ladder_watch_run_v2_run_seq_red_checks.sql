-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Two columns for the ladder watch rows. v1 is live since 2026-12-25 06:22Z, so they are added here.
--
-- run_seq: counted on the host, one per cron run. A skipped number is a run whose row was lost. No skipped
--   number across a hole in time means no run got as far as being counted. NULL: the counter could not be
--   used, or the row was stored before this column was written.
-- red_checks: which checks are red, over the whole watch. Empty unless red. NULL: the row was stored before
--   this column was written, so a red row with NULL is "not recorded", never "nothing was red".
--
-- Nullable, no default, no backfill. Additive only.
-- Apply: docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_orion_ladder_watch_run_v2_run_seq_red_checks.sql
-- Rollback: ALTER TABLE orion_ladder_watch_run DROP COLUMN run_seq, DROP COLUMN red_checks;  (loses both)

ALTER TABLE orion_ladder_watch_run
    ADD COLUMN IF NOT EXISTS run_seq integer,
    ADD COLUMN IF NOT EXISTS red_checks text[];
