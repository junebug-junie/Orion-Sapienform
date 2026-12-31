-- Hand-apply only. Not a services/orion-sql-db migration.
--
-- DROP CONSTRAINT is not on the post-pull auto-apply allowlist. A refused
-- file in services/orion-sql-db holds every later file in filename order.
-- That hold was keeping manual_migration_vision_scene_inventory_observed_at_idx.sql
-- from auto-applying. This rewrite lives here so it cannot hold that index
-- or any later additive migration.
--
-- Apply AFTER services/orion-sql-db/manual_migration_rhythm_clock_measure_v2.sql.
-- The coverage check names source_coverage_sec, which v2 adds.
--
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql
--
-- NOT VALID, and this file does not VALIDATE CONSTRAINT.
-- Rows written under the old check can store a phase whose median gap is
-- under 30 s (attention_frames ~2 s, vision_scene_inventory ~5 s). VALIDATE
-- CONSTRAINT would scan those rows, fail, and the new check would not land.
-- NOT VALID checks new inserts and updates. Old rows stay as they are.
--
-- The drift checker reads tables, columns, and indexes. It does not read
-- pg_constraint, so it cannot tell whether this file ran. After apply, run:
--
--   SELECT conname, convalidated
--   FROM pg_constraint
--   WHERE conrelid = 'public.rhythm_clock_measure'::regclass
--     AND conname IN (
--       'rhythm_clock_measure_regular_phase',
--       'rhythm_clock_measure_coverage'
--     );
--
-- Expect two rows. convalidated = false is the NOT VALID state. That is
-- expected. A missing name means this file did not land.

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
