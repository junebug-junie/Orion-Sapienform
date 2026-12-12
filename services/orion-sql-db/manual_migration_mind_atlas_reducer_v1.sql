-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Mind atlas Patch 2 (docs/superpowers/specs/2026-12-10-mind-atlas-design.md).
-- Contacts, windows, and concepts. Writer: orion-sql-writer off orion:mind_atlas:batch
-- (mind.atlas.batch.v1). Producer: orion-field-digester, orion/mind_atlas/cycle.py.
-- A repeated publish replaces that window. Thought-path work is stamped onto
-- bus_tract.calls / gpu / enriched_at, which Patch 1 already added.
--
-- Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--   < services/orion-sql-db/manual_migration_mind_atlas_reducer_v1.sql
-- Rollback: DROP TABLE mind_atlas_concept, mind_atlas_window, mind_atlas_contact;

CREATE TABLE IF NOT EXISTS mind_atlas_contact (
    bucket_start      timestamptz NOT NULL,
    grain             text NOT NULL,
    rail              text NOT NULL,
    src_kind          text NOT NULL,
    src               text NOT NULL,
    dst_kind          text NOT NULL,
    dst               text NOT NULL,
    count             integer NOT NULL,
    work_tokens       double precision NOT NULL,
    work_gpu_sec      double precision NOT NULL,
    latency_mean_sec  double precision,
    PRIMARY KEY (bucket_start, grain, rail, src_kind, src, dst_kind, dst)
);

CREATE TABLE IF NOT EXISTS mind_atlas_window (
    window_start        timestamptz NOT NULL,
    grain               text NOT NULL,
    window_end          timestamptz NOT NULL,
    partial             boolean NOT NULL,
    unattributed_share  double precision NOT NULL,
    measures            jsonb NOT NULL,
    rail_share          jsonb NOT NULL,
    dark_rails          jsonb NOT NULL,
    PRIMARY KEY (window_start, grain)
);

CREATE TABLE IF NOT EXISTS mind_atlas_concept (
    window_start  timestamptz NOT NULL,
    grain         text NOT NULL,
    concept_id    text NOT NULL,
    level         integer NOT NULL,
    name_terms    text NOT NULL DEFAULT '',
    name_from     text NOT NULL DEFAULT 'members',
    members       jsonb NOT NULL,
    mass          double precision NOT NULL,
    parent_ids    jsonb NOT NULL,
    event         text NOT NULL,
    PRIMARY KEY (window_start, grain, concept_id)
);
-- No extra index on (window_start, grain). The primary key already starts
-- with those two columns, so a lookup for one window uses it.
