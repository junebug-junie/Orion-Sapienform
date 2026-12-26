-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Short list of unfinished unadmitted durable runs (issue #5903).
-- GPU-booked runs stay on durable_admission_runs. This table is only the older
-- runner path: start_run inserts, finish/abandon sets terminal, boot reads
-- terminal IS NULL and opens those checkpoint ids. No checkpoint walk.
--
-- Writer: orion-durable-runs (orion/durable_runs/open_run_store.py).
-- Grants are not in this file (auto-apply takes no GRANT):
--   config/integration/postgres_table_writers.yaml  (pull grants orion_durable_runs)
--   scripts/sql/2026-12-25_grant_orion_readonly_durable_runner_open_runs.sql
CREATE TABLE IF NOT EXISTS durable_runner_open_runs (
    run_id text PRIMARY KEY,
    workflow text NOT NULL,
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    terminal text CHECK (terminal IS NULL OR terminal IN ('completed', 'failed', 'abandoned'))
);
CREATE INDEX IF NOT EXISTS durable_runner_open_runs_unfinished
    ON durable_runner_open_runs (started_at, run_id) WHERE terminal IS NULL;
