-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Layer A1 round 2. A database that already ran v1 does not pick up new
-- columns from CREATE TABLE IF NOT EXISTS. This file adds them, and replaces
-- the phase check that required a phase whenever spread < 1.
--
-- A gap under 30 s, or a spread in [0.9, 1) with no stored yesterday, now
-- writes a null phase. That row cannot insert while the v1 check is in place.
-- NOT VALID so the replace does not scan the table under a lock. New inserts
-- and the daily upsert are checked. Old rows stay.
--
-- DROP CONSTRAINT is not on the auto-apply allowlist, so this file is applied
-- by hand. Run it outside a failed deploy:
--   psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_rhythm_clock_measure_v2.sql
--
-- 30-day retention stays the table-size horizon. Overlapping 14-day windows
-- share 13 days, so day-over-day deltas are weak. Longer drift needs a longer
-- retention later. source_coverage_sec is the span from the first tick to the
-- last inside one window, not a longer history.

ALTER TABLE rhythm_clock_measure
    ADD COLUMN IF NOT EXISTS source_first_tick_at timestamptz,
    ADD COLUMN IF NOT EXISTS source_coverage_sec double precision;

ALTER TABLE rhythm_clock_measure DROP CONSTRAINT IF EXISTS rhythm_clock_measure_regular_phase;

ALTER TABLE rhythm_clock_measure
    ADD CONSTRAINT rhythm_clock_measure_regular_phase CHECK (
        (
            last_event_phase IS NULL
            OR (
                spread IS NOT NULL
                AND spread < 1
                AND median_tick_gap_sec >= 30
            )
        )
        AND (
            last_event_phase IS NOT NULL
            OR spread IS NULL
            OR spread >= 0.9
            OR median_tick_gap_sec IS NULL
            OR median_tick_gap_sec < 30
        )
    ) NOT VALID;

ALTER TABLE rhythm_clock_measure DROP CONSTRAINT IF EXISTS rhythm_clock_measure_coverage;

ALTER TABLE rhythm_clock_measure
    ADD CONSTRAINT rhythm_clock_measure_coverage CHECK (
        source_coverage_sec IS NULL OR source_coverage_sec >= 0
    ) NOT VALID;
