-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Daily work-in-play page (docs/superpowers/specs/2026-12-25-dev-arcs-roundup-design.md).
-- Writer: Hub scripts/arcs_roundup_loop.py. Readers: GET /api/arcs, dig arcs (orion_readonly).
-- Additive DDL only. Grant is a separate hand-applied file:
--   scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql

CREATE TABLE IF NOT EXISTS orion_dev_arc_roundup (
    day_id      date PRIMARY KEY,
    written_at  timestamptz NOT NULL,
    payload     jsonb NOT NULL,
    sources     jsonb NOT NULL
);
