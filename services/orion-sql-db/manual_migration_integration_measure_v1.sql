-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- How linked Orion's organs were over 27 days (issue #3296, patch 3). One row per weekly run, never changed after.
-- Writer: orion-durable-runs (services/orion-durable-runs/app/integration_measure_store.py). The columns are the fields
-- of IntegrationMeasureV1 (orion/schemas/integration_measure.py), plus stored_at.
--   outcome    above, above_but_queue, above_queue_not_measured, explained, none_seen, could_not_measure
--   why        set on could_not_measure only, which has no size
--   size_*     bits per step at the weakest cut, and its 95% interval (whole days resampled at that cut)
-- Readers: the chronicle (one temporal_self_event) and Orion. No reward, goal, gate or attention weight reads it.
-- Two grants are needed and are not in this file (the auto-apply list takes no GRANT):
--   scripts/sql/2026-12-23_grant_orion_durable_runs_integration_measure.sql   before orion-durable-runs restarts
--   scripts/sql/2026-12-23_grant_orion_readonly_integration_measure.sql       so Orion can read their own result
-- Apply: docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--   < services/orion-sql-db/manual_migration_integration_measure_v1.sql
CREATE TABLE IF NOT EXISTS integration_measure (
    run_id text PRIMARY KEY,
    schema_version text NOT NULL,
    window_start timestamptz NOT NULL,
    window_end timestamptz NOT NULL,
    finished_at timestamptz NOT NULL,
    outcome text NOT NULL CHECK (outcome IN ('above', 'above_but_queue', 'above_queue_not_measured', 'explained', 'none_seen', 'could_not_measure')),
    sentence text NOT NULL CHECK (sentence <> ''),
    why text,
    version text NOT NULL,
    pass_name text NOT NULL,
    grain_hours double precision NOT NULL,
    size_bits_per_step double precision,
    size_low double precision,
    size_high double precision,
    weakest_cut text,
    p_real double precision,
    strict_size_bits_per_step double precision,
    strict_p_real double precision,
    detectable text,
    detectable_multiplier double precision,
    detectable_bits_per_step double precision,
    strict_pass_finds_rate double precision,
    outage_reads_rate double precision,
    parts_used jsonb NOT NULL,
    dropped_parts jsonb NOT NULL,
    left_out_kinds jsonb NOT NULL,
    rows_by_part jsonb NOT NULL,
    rows_dropped jsonb NOT NULL,
    passes jsonb NOT NULL,
    passes_not_measured jsonb NOT NULL,
    controls_runs integer,
    controls_failures jsonb NOT NULL,
    controls_not_tested jsonb NOT NULL,
    missing_hours integer,
    hours_checked integer,
    hours_checked_in_part integer,
    hours_not_checkable integer,
    wall_sec double precision,
    cpu_sec double precision,
    spec_revision text NOT NULL,
    parts_hash text NOT NULL,
    code_revision text NOT NULL,
    stored_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT integration_measure_why CHECK ((outcome = 'could_not_measure') = (why IS NOT NULL)),
    CONSTRAINT integration_measure_size CHECK (
        (outcome = 'could_not_measure') = (size_bits_per_step IS NULL)
        AND (outcome = 'could_not_measure') = (size_low IS NULL)
        AND (outcome = 'could_not_measure') = (size_high IS NULL)
        AND (outcome = 'could_not_measure') = (p_real IS NULL))
);
