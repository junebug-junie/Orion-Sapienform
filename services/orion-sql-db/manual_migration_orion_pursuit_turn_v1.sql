-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- The next turn of a pursuit (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, part 2).
-- Contract: orion/schemas/orion_pursuit.py OrionPursuitTurnV1. Single writer: services/orion-durable-runs/app/pursuit_turns.py.
--
-- One row for each turn that came due. No claimed_at: it waits, and held_by says for what. Claimed: request is the exact durable-run request,
-- so a restart sends the same one. began_at: the turn got its GPU seat, and only then does it count against the day.
--
-- Additive and idempotent (post-pull auto-apply allowlist: create table / create index only). After manual_migration_orion_pursuit_v1.sql.
-- Rollback: manual_migration_orion_pursuit_turn_v1_rollback.sql

CREATE TABLE IF NOT EXISTS orion_pursuit_turn (
    run_id        text PRIMARY KEY,
    pursuit_id    text NOT NULL,
    claim_no      integer NOT NULL CHECK (claim_no >= 1),
    choice_at     timestamptz NOT NULL,          -- orion_pursuit.state_at of the choice it carries out
    next_kind     text NOT NULL CHECK (next_kind IN ('now', 'at', 'wait')),
    wait_ref      text,
    due_at        timestamptz NOT NULL,          -- when the loop first saw it due. The oldest goes first
    held_by       text,
    claimed_at    timestamptz,                   -- its run was asked for. Starving is counted from here
    request       jsonb,
    began_at      timestamptz,
    turn_no       integer,
    turn_ids      text[] NOT NULL DEFAULT '{}',  -- one per attempt
    ended_at      timestamptz,
    ended_as      text CHECK (ended_as IN ('ran', 'not_needed', 'starved', 'could_not_start', 'switched_off')),
    end_note      text,
    CONSTRAINT orion_pursuit_turn_claim_whole CHECK ((claimed_at IS NULL) = (request IS NULL)),
    CONSTRAINT orion_pursuit_turn_end_whole CHECK ((ended_at IS NULL) = (ended_as IS NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_orion_pursuit_turn_claim ON orion_pursuit_turn (pursuit_id, claim_no);
CREATE UNIQUE INDEX IF NOT EXISTS uq_orion_pursuit_turn_one_open ON orion_pursuit_turn (pursuit_id) WHERE ended_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_turn_began ON orion_pursuit_turn (began_at) WHERE began_at IS NOT NULL;
