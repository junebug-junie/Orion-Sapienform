-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- The experience graph's links and Orion's working context (issue #5155, tasks A4, A7, A8).
-- Designs: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md (steps 3a),
--          docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md (layer A2).
--
-- experience_edge: one stored link between two stored things, each written kind:id (orion/refs.py canonical_ref).
--   observed_at is when the source record was stored; written_at is when this row was. A replay reads observed_at.
--   origin is 'earned' (the record came after the link writers were switched on) or 'backfill:<writer>'.
-- working_context_snapshot: what was within reach at one moment. A measurement, not an experience.
-- experience_shown_shuffle: one row per read that could have been shuffled: whether it was, the order its list was shown
--   in, which rows were pinned, and which were there because the reader holds something they are about. In its OWN table
--   on purpose: orion_readonly can read all of experience_shown. The order is here for the same reason (an unshuffled list
--   never shows one organ twice before another once, so the order alone would give a shuffled read away);
--   experience_shown.event_ids of these reads is sorted by id. Never grant this table; Orion reads it
--   through orion_scope.experience_shown_shuffle, which opens by itself
--   (scripts/sql/2026-12-15_grant_orion_readonly_rhythm.sql).
-- experience_blind_window: when a hidden mark opens. No row: still hidden.
--
-- Apply BEFORE deploying orion-durable-runs, and then its role grants
-- (scripts/sql/2026-12-15_grant_orion_durable_runs_experience_graph.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_experience_graph_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS experience_edge (
    from_ref text NOT NULL,
    to_ref text NOT NULL,
    kind text NOT NULL,
    weight double precision NOT NULL,
    evidence_ref text NOT NULL,
    written_by text NOT NULL,
    origin text NOT NULL,
    observed_at timestamptz NOT NULL,
    written_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (from_ref, to_ref, kind, evidence_ref)
);
CREATE INDEX IF NOT EXISTS idx_experience_edge_to ON experience_edge (to_ref);
CREATE INDEX IF NOT EXISTS idx_experience_edge_observed ON experience_edge (observed_at);

CREATE TABLE IF NOT EXISTS working_context_snapshot (
    snapshot_id text PRIMARY KEY,
    at timestamptz NOT NULL,
    reason text NOT NULL,
    held jsonb NOT NULL,
    things jsonb NOT NULL,
    things_total integer NOT NULL,
    links integer NOT NULL,
    concerns_read boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_working_context_snapshot_at ON working_context_snapshot (at);

CREATE TABLE IF NOT EXISTS experience_shown_shuffle (
    shown_id text PRIMARY KEY,
    shuffled boolean NOT NULL,
    share double precision NOT NULL,
    shown_order text[] NOT NULL,
    pinned_ids text[] NOT NULL,
    held_ids text[] NOT NULL,
    drawn_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS experience_blind_window (
    window_id text PRIMARY KEY,
    closes_at timestamptz NOT NULL
);
