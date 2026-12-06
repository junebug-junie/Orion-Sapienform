-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Layer A1 clock measure (R10, R23, R24). One row per clock per window.
-- Writer: the daily reducer on orion-durable-runs.
-- Read grant: scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql (R20, R29).
-- Source-table grants: scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql (#4504).
-- Retention: RHYTHM_MEASURE_RETENTION_DAYS (default 30, same horizon as gpu_pool_events).
-- The daily pass deletes rows with window_end older than that
-- (services/orion-durable-runs/app/rhythm_measure_loop.py). 0 keeps every row.
-- Apply: psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql

CREATE TABLE IF NOT EXISTS rhythm_clock_measure (
    clock_id              text NOT NULL,
    window_start          timestamptz NOT NULL,
    window_end            timestamptz NOT NULL,
    window_length_sec     double precision NOT NULL,
    tick_count            integer NOT NULL,
    rate_period_sec       double precision,
    median_tick_gap_sec   double precision,
    spread                double precision,
    active_day_share      double precision NOT NULL,
    hourly_tick_shares    double precision[] NOT NULL,
    last_event_phase      double precision,
    load_holds_ge_10m     integer,
    burst                 boolean NOT NULL,
    -- Null after a successful measure. Set when the pass skipped the clock
    -- (unverified_source, missing_table, measure_failed, upsert_failed).
    skip_reason           text,
    PRIMARY KEY (clock_id, window_end),
    CONSTRAINT rhythm_clock_measure_window CHECK (window_end >= window_start),
    CONSTRAINT rhythm_clock_measure_counts CHECK (
        tick_count >= 0
        AND window_length_sec >= 0
        AND active_day_share >= 0
        AND active_day_share <= 1
        AND cardinality(hourly_tick_shares) = 24
        AND (load_holds_ge_10m IS NULL OR load_holds_ge_10m >= 0)
    ),
    CONSTRAINT rhythm_clock_measure_burst_periods CHECK (
        (
            burst
            AND rate_period_sec IS NULL
            AND median_tick_gap_sec IS NULL
            AND spread IS NULL
            AND last_event_phase IS NULL
        )
        OR (
            NOT burst
            AND rate_period_sec > 0
            AND median_tick_gap_sec > 0
            AND spread >= 0
        )
    ),
    CONSTRAINT rhythm_clock_measure_phase CHECK (
        last_event_phase IS NULL
        OR (last_event_phase >= 0 AND last_event_phase < 1)
    ),
    CONSTRAINT rhythm_clock_measure_regular_phase CHECK (
        spread IS NULL
        OR spread >= 1
        OR last_event_phase IS NOT NULL
    )
);

-- Latest row for one clock (WHERE clock_id = $1 ORDER BY window_end DESC LIMIT 1)
-- uses PRIMARY KEY (clock_id, window_end) backward. This index serves one close across clocks.
CREATE INDEX IF NOT EXISTS idx_rhythm_clock_measure_window_end
    ON rhythm_clock_measure (window_end DESC);
