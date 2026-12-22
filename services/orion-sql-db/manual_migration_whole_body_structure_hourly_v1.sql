-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Causal geometry Layer 2, Patch 4 of docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md
-- (issue #3291).
--
-- whole_body_structure_hourly: one row per hour. Writer: orion-sql-writer off bus
-- orion:causal_geometry:structure (WholeBodyStructureV1, kind causal.geometry.structure.v1;
-- producer: orion-field-digester, orion/substrate/whole_body_structure_producer.py). Insert-only,
-- PK structure_id = "wbs:<window_end iso>". body_coupling and body_mind_coupling are
-- StructureFeatureV1 objects (observed, null_mean, null_sd, z, p_real, ...), NULL when the block
-- had too little data. sql-writer prunes rows older than 90 days behind the newest.
-- Reader: orion-hub /api/causal-geometry/structure.
-- sql-writer's create_all makes the same table at boot (index name matches SQLAlchemy's
-- index=True default); this file is the jsonb-typed operator contract. Additive only.
--
-- Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_whole_body_structure_hourly_v1.sql
-- Rollback: DROP TABLE whole_body_structure_hourly;  (loses the stored history)

CREATE TABLE IF NOT EXISTS whole_body_structure_hourly (
    structure_id        text PRIMARY KEY,
    generated_at        timestamptz NOT NULL,
    window_start        timestamptz NOT NULL,
    window_end          timestamptz NOT NULL,
    span_start          timestamptz NOT NULL,
    insufficient_data   boolean NOT NULL,
    body_coupling       jsonb,
    body_mind_coupling  jsonb,
    source_row_counts   jsonb NOT NULL,
    notes               jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_whole_body_structure_hourly_window_end ON whole_body_structure_hourly (window_end);
