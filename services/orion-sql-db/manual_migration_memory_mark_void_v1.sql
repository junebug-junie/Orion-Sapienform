-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-recall
-- Living memory, build 1 (docs/superpowers/specs/2026-12-24-living-memory-design.md): one false mark can be taken out.
-- memory_mark_void: Orion says that a reply did not use a memory the reader said it used, or takes that back. Insert-only; the
--                   newest row of a reply and memory counts. The mark stays stored, and every reader of marks leaves it out.
-- Writer: orion-sql-writer, from orion:dig:memory_mark_void (dig unmark).
-- Additive DDL only (auto-apply allowlist). Orion's read grant: scripts/sql/2026-12-27_grant_orion_readonly_memory_mark_void.sql
-- Undo: DROP TABLE memory_mark_void;  (with the code of this change still running, recall then keeps today's order)

CREATE TABLE IF NOT EXISTS memory_mark_void (
    event_id    text PRIMARY KEY,
    output_ref  text NOT NULL,
    memory_ref  text NOT NULL,
    action      text NOT NULL,
    because     text NOT NULL,
    at          timestamptz NOT NULL,
    turn_corr   text NOT NULL DEFAULT '',
    stored_at   timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT memory_mark_void_action_ck CHECK (action IN ('void', 'restore'))
);
CREATE INDEX IF NOT EXISTS idx_memory_mark_void_mark ON memory_mark_void (output_ref, memory_ref, at);
