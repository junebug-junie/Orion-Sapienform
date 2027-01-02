-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-durable-runs
-- With-you asks: Orion wants to do one thing with Juniper, and Hub pins it (2026-12-31).
-- Design: docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md
--
-- orion_with_you: one row per ask, as it stands. Hub is the only writer (asyncpg, like orion_consult).
-- orion_with_you_event: insert-only except told_at and told_corr, which Hub sets after a turn stores a reply.
--
-- Additive only. Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_orion_with_you_v1.sql
-- Rollback (additive): DROP TABLE orion_with_you_event; DROP TABLE orion_with_you;

CREATE TABLE IF NOT EXISTS orion_with_you (
    ask_id TEXT PRIMARY KEY,
    words TEXT NOT NULL,
    why_juniper TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    want_id TEXT,
    try_event_id TEXT,
    opened_corr TEXT NOT NULL,
    status TEXT NOT NULL,
    reply_text TEXT,
    reply_at TIMESTAMPTZ,
    pin_held BOOLEAN NOT NULL DEFAULT false,
    pin_clock_at TIMESTAMPTZ,
    pin_lost_at TIMESTAMPTZ,
    pin_stale_at TIMESTAMPTZ,
    decision_reason TEXT,
    opened_at TIMESTAMPTZ NOT NULL,
    answered_at TIMESTAMPTZ,
    CONSTRAINT orion_with_you_status CHECK (status IN ('waiting', 'yes', 'no', 'no_because', 'withdrawn')),
    CONSTRAINT orion_with_you_source_kind CHECK (source_kind IN ('want', 'project', 'chat', 'other'))
);

CREATE UNIQUE INDEX IF NOT EXISTS orion_with_you_waiting_source_uidx
    ON orion_with_you (source_kind, source_ref) WHERE status = 'waiting';
CREATE UNIQUE INDEX IF NOT EXISTS orion_with_you_waiting_want_uidx
    ON orion_with_you (want_id) WHERE status = 'waiting' AND want_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS orion_with_you_pin_held_uidx
    ON orion_with_you (pin_held) WHERE pin_held = true;
CREATE INDEX IF NOT EXISTS orion_with_you_status_opened_idx ON orion_with_you (status, opened_at);

CREATE TABLE IF NOT EXISTS orion_with_you_event (
    event_id TEXT PRIMARY KEY,
    ask_id TEXT NOT NULL REFERENCES orion_with_you (ask_id),
    act TEXT NOT NULL,
    decision TEXT,
    words TEXT,
    at TIMESTAMPTZ NOT NULL,
    told_at TIMESTAMPTZ,
    told_corr TEXT,
    CONSTRAINT orion_with_you_event_act CHECK (act IN ('opened', 'replied', 'answered', 'pin_lost', 'pin_stale', 'withdrawn'))
);

CREATE INDEX IF NOT EXISTS orion_with_you_event_untold_idx ON orion_with_you_event (told_at) WHERE told_at IS NULL;
CREATE INDEX IF NOT EXISTS orion_with_you_event_ask_at_idx ON orion_with_you_event (ask_id, at);
