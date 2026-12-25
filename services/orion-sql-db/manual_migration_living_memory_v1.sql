-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-recall, orion-durable-runs
-- Living memory, build 1 (docs/superpowers/specs/2026-12-24-living-memory-design.md): use leaves a mark.
-- memory_use_reading: one finished chat turn, read once by a local model: which of the memories it was offered did the reply use?
-- memory_mark:        one row per memory a reply used, with the reply's own words. Facts only: nearness and paths are worked
--                     out from these rows each time (orion/living_memory/fold.py) and stored nowhere.
-- memory_hold_event:  Orion keeps a memory from fading, or lets it go. Insert-only; the newest row of a memory counts.
-- Writer: orion-sql-writer, from orion:memory:use_reading (orion-durable-runs) and orion:dig:memory_hold (dig hold / dig letgo).
-- Additive DDL only (auto-apply allowlist). Orion's read grant: scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql
-- Undo: DROP TABLE memory_mark, memory_use_reading, memory_hold_event;  (recall then keeps today's order)

CREATE TABLE IF NOT EXISTS memory_use_reading (
    reading_id          text PRIMARY KEY,
    organ               text NOT NULL,
    correlation_id      text NOT NULL,
    output_ref          text NOT NULL,
    list_refs           jsonb NOT NULL,
    output_at           timestamptz NOT NULL,
    read_at             timestamptz NOT NULL,
    status              text NOT NULL,
    offered             jsonb NOT NULL,
    without_text        jsonb NOT NULL,
    decoys              jsonb NOT NULL,
    decoys_claimed      jsonb NOT NULL,
    marks               integer NOT NULL,
    quote_not_in_reply  integer NOT NULL,
    unknown_label       integer NOT NULL,
    list_degraded       boolean NOT NULL,
    model_id            text NOT NULL,
    prompt_version      text NOT NULL,
    stored_at           timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT memory_use_reading_status_ck CHECK (status IN ('read', 'unreadable'))
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_use_reading_output ON memory_use_reading (output_ref);
CREATE INDEX IF NOT EXISTS idx_memory_use_reading_at ON memory_use_reading (output_at);

CREATE TABLE IF NOT EXISTS memory_mark (
    reading_id  text NOT NULL,
    memory_ref  text NOT NULL,
    organ       text NOT NULL,
    output_ref  text NOT NULL,
    output_at   timestamptz NOT NULL,
    quote       text NOT NULL,
    PRIMARY KEY (reading_id, memory_ref)
);
CREATE INDEX IF NOT EXISTS idx_memory_mark_ref ON memory_mark (memory_ref, output_at);
CREATE INDEX IF NOT EXISTS idx_memory_mark_at ON memory_mark (output_at);

-- The reading, sql-writer's check and the report all find a turn's recalls by this. 127 MB on 2026-12-25: built in about a second,
-- during which recall's own telemetry insert waits.
CREATE INDEX IF NOT EXISTS idx_recall_telemetry_corr_id ON recall_telemetry (corr_id);

CREATE TABLE IF NOT EXISTS memory_hold_event (
    event_id    text PRIMARY KEY,
    memory_ref  text NOT NULL,
    action      text NOT NULL,
    because     text NOT NULL,
    at          timestamptz NOT NULL,
    turn_corr   text NOT NULL DEFAULT '',
    stored_at   timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT memory_hold_event_action_ck CHECK (action IN ('hold', 'release'))
);
CREATE INDEX IF NOT EXISTS idx_memory_hold_event_ref ON memory_hold_event (memory_ref, at);
