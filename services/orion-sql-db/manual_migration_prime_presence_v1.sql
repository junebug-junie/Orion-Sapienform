-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Prime's presence, and how long a stored surprise waits for Prime to read it (issue #5156, tasks B4 and B5).
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md (step 2).
--
-- prime_presence_event: one row for each change of presence (off, present) or activation (low_activity, gathering, wake).
--   seq counts up by one within an epoch; a new epoch starts when the saved value was lost. A missing seq is a change that was
--   never stored; orion-durable-runs counts them in /health.
--   body: the arousal level read then, "unknown" when there was no usable reading. switched_by, switched_why: what wrote
--   the switch; switched_at: when. No CHECK on activation and reason: their lists grow, and orion/schemas/presence.py refuses any other value. A measurement, not an experience: not in Temporal Self.
-- prime_surprise_read: the first time Prime's hunger read was given a surprise. saved_at is when the chronicle stored it,
--   read_at when Prime read it, due_at when Prime would have read it with no message. A due_at before read_at: Prime read later
--   than planned.
-- prime_presence_switch: every time the OFF switch was written in Hub (click), whether or not Prime was running to obey it,
--   and every time orion-durable-runs put it back after Redis lost it (put_back; switched_at names the click). Kept for good.
--
-- Apply BEFORE deploying orion-durable-runs, and then its role grants
-- (scripts/sql/2026-12-16_grant_orion_durable_runs_prime_presence.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_prime_presence_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS prime_presence_event (
    event_id text PRIMARY KEY,
    epoch text NOT NULL,
    seq bigint NOT NULL CHECK (seq >= 1),
    at timestamptz NOT NULL,
    presence text NOT NULL CHECK (presence IN ('off', 'present')),
    activation text NOT NULL,
    reason text NOT NULL,
    cause_ref text,
    body text,
    switched_by text,
    switched_why text,
    switched_at timestamptz,
    stored_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_prime_presence_event_at ON prime_presence_event (at);

CREATE TABLE IF NOT EXISTS prime_surprise_read (
    event_id text PRIMARY KEY,
    saved_at timestamptz NOT NULL,
    read_at timestamptz NOT NULL,
    due_at timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS prime_presence_switch (
    kind text NOT NULL CHECK (kind IN ('click', 'put_back')),
    at timestamptz NOT NULL,
    off boolean NOT NULL,
    switched_at timestamptz NOT NULL,
    switched_by text NOT NULL,
    switched_why text,
    PRIMARY KEY (kind, at)
);
