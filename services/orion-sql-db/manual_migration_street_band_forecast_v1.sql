-- ORION-MIGRATION-REQUIRED-BY: orion-prediction, orion-actions, orion-durable-runs
-- The walkway by parts of the day: what Orion said about people, dogs and the mail truck, and what came.
-- Design: docs/superpowers/specs/2026-12-30-street-bands-design.md. Model: orion/prediction/street_bands.py.
-- flat_p is the guess with no knowledge of the hour; beating it is the test.
CREATE TABLE IF NOT EXISTS street_band_forecast (
    forecast_id   TEXT PRIMARY KEY,
    stream_id     TEXT NOT NULL,
    subject       TEXT NOT NULL,
    local_date    DATE NOT NULL,
    band_start    INTEGER NOT NULL,
    band_end      INTEGER NOT NULL,
    window_start  TIMESTAMPTZ NOT NULL,
    window_end    TIMESTAMPTZ NOT NULL,
    p             DOUBLE PRECISION NOT NULL,
    flat_p        DOUBLE PRECISION NOT NULL,
    count_low     INTEGER,
    count_high    INTEGER,
    support_days  INTEGER NOT NULL,
    model         TEXT NOT NULL,
    issued_at     TIMESTAMPTZ NOT NULL,
    status        TEXT NOT NULL DEFAULT 'open',
    actual_count  INTEGER,
    coverage      DOUBLE PRECISION,
    in_range      BOOLEAN,
    scored_at     TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS street_band_forecast_status_idx ON street_band_forecast (status, window_end);
CREATE INDEX IF NOT EXISTS street_band_forecast_day_idx ON street_band_forecast (stream_id, local_date);
