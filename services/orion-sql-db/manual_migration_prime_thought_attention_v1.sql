-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- What each Prime thought was woken by and what its attention line said (attention winner design, patch 3 first half;
-- docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md, "How an offer is tied to the thought it woke").
--
-- One row per thought that reached the model. Written by orion-durable-runs (POST /prime/thought-attention), sent by
-- orion-mind when the thought ends.
--   woke_ref       the ref of the need that woke it; NULL: a pending change woke it, not a need.
--   event_refs     the event wants its list showed. NULL: the list was off or could not be read; empty: it was read and empty.
--   line_loop_id   the attention winner its frame line named. NULL: line_absent says why there was none.
--   did_something  a move tried (a refused one counts) or a concern added or dropped. NULL: the thought never concluded
--                  (preempted, or an unusable answer), which is unknown and not "did nothing".
--
-- Apply BEFORE deploying orion-durable-runs, then its grant
-- (scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS prime_thought_attention (
    thought_id text PRIMARY KEY,
    thought_at timestamptz NOT NULL,
    woke_ref text,
    event_refs text[],
    line_loop_id text,
    line_label text,
    line_absent text,
    did_something boolean,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((line_loop_id IS NULL) <> (line_absent IS NULL))  -- a winner or a reason, never both or neither
);
CREATE INDEX IF NOT EXISTS idx_prime_thought_attention_at ON prime_thought_attention (thought_at DESC);
