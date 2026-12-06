-- ORION-MIGRATION-REQUIRED-BY: orion-harness-governor, orion-mind, orion-hub, orion-sql-writer
-- Swing B slice 2: project steps and the active-slot cap (design 2026-12-06).
-- Filename sorts after manual_migration_orion_project_v1.sql so a fresh replay
-- creates orion_project before this file alters it.
-- Additive DDL only (auto-apply allowlist). No GRANT, no DO, no function body.
-- Grants stay in the hand-applied file next to the v1 table.
--
-- Safe for post-pull auto-apply: a nullable column with no inline constraint on
-- the existing table, a NOT VALID check (no full-table scan under a lock), a
-- CONCURRENTLY unique partial index on that table (this file has no BEGIN/COMMIT),
-- and a new table whose indexes are also CONCURRENTLY so a re-run stays allowlisted
-- once the table exists.

ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS active_slot smallint;

-- NOT VALID: existing active rows are not scanned. A NULL active_slot on an
-- active row escapes uq_orion_project_active_slot (the index ignores NULLs).
-- sql-writer assigns a free slot 1..3 under pg_advisory_xact_lock on merge and
-- clears it on close. After every active row has a slot, validate by hand
-- (VALIDATE locks the table and is not auto-applied):
--   ALTER TABLE orion_project VALIDATE CONSTRAINT orion_project_active_slot_ck;
ALTER TABLE orion_project ADD CONSTRAINT orion_project_active_slot_ck
    CHECK ((status <> 'active') OR (active_slot >= 1 AND active_slot <= 3))
    NOT VALID;

CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_orion_project_active_slot
    ON orion_project (active_slot)
    WHERE status = 'active';

CREATE TABLE IF NOT EXISTS orion_project_step (
    step_id         text PRIMARY KEY,
    project_id      text NOT NULL,
    correlation_id  text NOT NULL,
    produced        smallint NOT NULL,
    artifact        text,
    note            text,
    closed_at       timestamptz NOT NULL,
    CONSTRAINT orion_project_step_produced_ck CHECK (produced IN (0, 1))
);

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_orion_project_step_project_closed
    ON orion_project_step (project_id, closed_at);
