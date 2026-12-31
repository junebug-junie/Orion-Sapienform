-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- The sentinels' ledger: one row per look, and what someone accepted as a region's new normal (issue #5157, task C1).
-- Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md. Schema: orion/schemas/scout.py.
--
-- scout_look: the forecast is stored before the read (status 'unavailable', reason 'not_read_yet'), then the same row gets
--   the read and the grade, once. A look that failed stays unavailable and is never stable. surprise_nats is after the
--   charge for looking often; raw_nats is before it. independent: null means unknown, or not graded. reason: why a look is
--   unavailable or inconclusive, or 'quiet_too_early' on a stable one.
--   picked_by and reach are hidden from Orion only while the comparison of modes runs: never grant this table to
--   orion_readonly, who reads orion_scope.scout_look (scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql).
-- scout_region_baseline: one row per acceptance. The newest row of a region counts. history_from: the region's history
--   starts again there. ended_at: the region has ended and leaves the list.
--
-- Apply BEFORE deploying orion-prediction, and then its role grants
-- (scripts/sql/2026-12-16_grant_orion_prediction_scouts.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_scout_look_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS scout_look (
    look_id text PRIMARY KEY,
    scout text NOT NULL CHECK (scout IN ('organ', 'graph')),
    region_id text NOT NULL,
    upstream text NOT NULL,
    silence_visible_h double precision,
    changed_since timestamptz,
    window_start timestamptz,
    forecast_json jsonb NOT NULL,
    forecast_at timestamptz NOT NULL,
    read_at timestamptz,
    status text NOT NULL CHECK (status IN ('stable', 'changed', 'unavailable', 'inconclusive')),
    surprise_nats double precision,
    raw_nats double precision,
    reach double precision NOT NULL,
    picked_by text NOT NULL CHECK (picked_by IN ('reach', 'explore')),
    opened_json jsonb NOT NULL,
    grading_json jsonb,
    independent boolean,
    reason text,
    CHECK (surprise_nats IS NULL OR status IN ('stable', 'changed'))
);
CREATE INDEX IF NOT EXISTS idx_scout_look_region_time ON scout_look (region_id, forecast_at);
CREATE INDEX IF NOT EXISTS idx_scout_look_time ON scout_look (forecast_at);

CREATE TABLE IF NOT EXISTS scout_region_baseline (
    region_id text NOT NULL,
    history_from timestamptz,
    ended_at timestamptz,
    accepted_by text NOT NULL,
    accepted_at timestamptz NOT NULL,
    PRIMARY KEY (region_id, accepted_at),
    CHECK ((history_from IS NULL) <> (ended_at IS NULL))
);
