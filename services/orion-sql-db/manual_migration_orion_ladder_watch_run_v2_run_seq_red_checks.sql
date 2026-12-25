-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Four columns for the ladder watch rows. v1 is live since 2026-12-25 06:22Z, so they are added here.
--
-- run_seq: counted on the host, one per cron run. A skipped number is a run whose row was lost. No skipped
--   number across a hole in time means no run got as far as being counted. NULL: the counter could not be
--   used, or the row was stored before this column was written.
-- run_counter: which counter, by host and the time it was made. A lost counter starts again at 1 under a new
--   name. Compare run_seq only inside one run_counter.
-- red_checks: which checks are red, over the whole watch. Empty unless red. NULL: the row was stored before
--   this column was written, so a red row with NULL is "not recorded", never "nothing was red".
-- red_checks_total: how many checks are red. More than red_checks holds only when that list is full (64).
--
-- Nullable, no default, no backfill. Additive only.
-- Apply: docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_orion_ladder_watch_run_v2_run_seq_red_checks.sql
-- Rollback: ALTER TABLE orion_ladder_watch_run DROP COLUMN run_seq, DROP COLUMN run_counter,
--   DROP COLUMN red_checks, DROP COLUMN red_checks_total;  (loses all four)

ALTER TABLE orion_ladder_watch_run
    ADD COLUMN IF NOT EXISTS run_seq integer,
    ADD COLUMN IF NOT EXISTS run_counter text,
    ADD COLUMN IF NOT EXISTS red_checks text[],
    ADD COLUMN IF NOT EXISTS red_checks_total integer;
