-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs
-- Body car Phase 4 storage (docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md §4.1).
--
-- embodied_action: one row per Pi action id (attended nudge, RC, later Orion). orion-sql-writer upserts
-- it from orion:physical_body:outcome (accepted -> applied -> completed/failed/...). status holds the
-- latest terminal status once one arrived, else the latest status. timeline keeps every distinct
-- (status, observed_at) once, so an outbox replay adds nothing.
-- motion_observed is NULL unless a witness independent of the motor path saw the car move
-- (witness_reason = 'witnessed'). It is never derived from status: the Uno ack is not motion.
--
-- embodied_body_event: append-only change events (link_lost / link_restored / session_opened /
-- control_changed / fault) from orion:physical_body:state rows the runtime marked with change_kind.
-- Heartbeats are never stored. event_id is the outbox event id (pbs-<hex>); a replay is a no-op.
--
-- Single writer: orion-sql-writer (app/physical_body_persist.py). Reader: orion-durable-runs
-- Temporal Self adapters (embodied_action / embodied_body_event source kinds).
-- orion_readonly SELECT: scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql (kept out of
-- this file so it stays auto-applicable: GRANT is not on the post-pull allowlist).
--
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_embodied_body_v1.sql
-- Undo (destructive, Juniper approval only): manual_migration_embodied_body_v1_rollback.sql

CREATE TABLE IF NOT EXISTS embodied_action (
    action_id        text PRIMARY KEY,
    body_id          text NOT NULL,
    node             text,
    source           text,
    who              text,
    correlation_id   text,
    requested        jsonb NOT NULL DEFAULT '{}'::jsonb,
    applied          jsonb NOT NULL DEFAULT '{}'::jsonb,
    status           text NOT NULL,
    reason           text,
    motion_observed  boolean,
    witness_reason   text,
    witness          jsonb NOT NULL DEFAULT '{}'::jsonb,
    timeline         jsonb NOT NULL DEFAULT '[]'::jsonb,
    uno_session      text,
    seq              bigint,
    cmd_id           text,
    started_at       timestamptz,
    ended_at         timestamptz,
    received_at      timestamptz NOT NULL DEFAULT now(),
    stored_at        timestamptz NOT NULL DEFAULT now(),
    evidence_refs    text[] NOT NULL DEFAULT '{}'
);
-- Temporal Self reader and dig body read recent rows by time.
CREATE INDEX IF NOT EXISTS embodied_action_started_idx ON embodied_action (started_at DESC);
CREATE INDEX IF NOT EXISTS embodied_action_stored_idx ON embodied_action (stored_at DESC);

CREATE TABLE IF NOT EXISTS embodied_body_event (
    event_id     text PRIMARY KEY,
    body_id      text NOT NULL,
    node         text,
    kind         text NOT NULL,
    from_value   text,
    to_value     text,
    detail       jsonb NOT NULL DEFAULT '{}'::jsonb,
    observed_at  timestamptz NOT NULL,
    received_at  timestamptz NOT NULL DEFAULT now(),
    stored_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS embodied_body_event_observed_idx ON embodied_body_event (observed_at DESC);
-- Temporal Self reads body events by stored_at (Athena's clock), as it does embodied_action.
CREATE INDEX IF NOT EXISTS embodied_body_event_stored_idx ON embodied_body_event (stored_at DESC);
CREATE INDEX IF NOT EXISTS embodied_body_event_kind_idx ON embodied_body_event (kind, observed_at DESC);
