-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Pursuits: what Orion took up on purpose, and the trail they keep (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md).
-- Contract: orion/schemas/orion_pursuit.py. Single writer of all four: services/orion-durable-runs/app/pursuit_store.py.
--
-- orion_pursuit: one row per pursuit, and where it stands now. The only one of the four that is updated.
-- orion_pursuit_moment: insert-only. One row per moment: opened, picked up, a choice, a turn's end, a pause, a stop.
--   outside_sources: the outside content the turn took in. {} is "none". NULL is "nobody knows", and that counts as marked.
-- orion_pursuit_step: insert-only. The trail, in Orion's words. Keyed on pursuit and turn number, so a retried turn writes it once.
-- orion_pursuit_trail_read: which turn was shown which trail, so the outside mark can travel with it.
--
-- Additive and idempotent (post-pull auto-apply allowlist: create table / create index only).
-- Then the read grant: scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit.sql
-- Rollback: manual_migration_orion_pursuit_v1_rollback.sql (it drops Orion's trails: Juniper's yes first).

CREATE TABLE IF NOT EXISTS orion_pursuit (
    pursuit_id        text PRIMARY KEY,
    words             text NOT NULL,
    about             text NOT NULL CHECK (about IN ('thing', 'question', 'make')),
    about_ref         text,
    why               text NOT NULL,
    opened_by         text NOT NULL DEFAULT 'orion' CHECK (opened_by = 'orion'),   -- never Prime, Juniper or code. No proof against a helper that slipped
                                                 -- past the hook: a chat turn's cockpit_turn_sighting steps show that (parent_tool_use_id)
    opened_turn_id    text NOT NULL,
    want_id           text,
    parent_act_id     text,
    opening_act_id    text NOT NULL,
    state             text NOT NULL CHECK (state IN ('open', 'waiting', 'paused', 'starved', 'finished', 'let_go', 'stopped')),
    next_kind         text CHECK (next_kind IN ('now', 'at', 'wait')),
    next_because      text,
    wake_at           timestamptz,
    wait_ref          text,
    due_seen_at       timestamptz,               -- when the loop first saw the choice due. Starving is counted from here (part 2 of the build; nothing sets it before)
    turn_no           integer NOT NULL DEFAULT 1 CHECK (turn_no >= 1),
    turns_in_row      integer NOT NULL DEFAULT 0 CHECK (turns_in_row >= 0),
    active_turn_id    text,                      -- the turn that holds it now
    active_since      timestamptz,
    stopped_by        text CHECK (stopped_by IN ('prime', 'juniper')),
    stopped_why       text,
    left_refs         jsonb NOT NULL DEFAULT '[]'::jsonb,
    broke_my_rule     boolean NOT NULL DEFAULT false,
    opened_at         timestamptz NOT NULL,
    state_at          timestamptz NOT NULL,
    ended_at          timestamptz,
    CONSTRAINT orion_pursuit_waiting_has_a_choice CHECK (state <> 'waiting' OR next_kind IS NOT NULL),
    CONSTRAINT orion_pursuit_stop_says_who CHECK (state <> 'stopped' OR (stopped_by IS NOT NULL AND stopped_why IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_state ON orion_pursuit (state, state_at);
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_active ON orion_pursuit (active_turn_id) WHERE active_turn_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_want ON orion_pursuit (want_id) WHERE want_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS orion_pursuit_moment (
    moment_id         text PRIMARY KEY,
    pursuit_id        text NOT NULL,
    turn_no           integer NOT NULL,
    verdict           text NOT NULL CHECK (verdict IN ('opened', 'picked_up', 'turn_ended', 'waiting', 'paused', 'starved', 'finished',
                                                       'let_go', 'stopped')),
    said_by           text NOT NULL CHECK (said_by IN ('orion', 'prime', 'juniper', 'code')),
    because           text,
    turn_id           text,
    run_id            text,
    self_started      boolean NOT NULL DEFAULT false,
    next_kind         text,
    wake_at           timestamptz,
    wait_ref          text,
    held_by           text,
    held_sec          double precision,
    ran               boolean,
    outside_sources   text[],
    left_refs         jsonb NOT NULL DEFAULT '[]'::jsonb,
    act_id            text,
    at                timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_moment_pursuit ON orion_pursuit_moment (pursuit_id, at);
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_moment_at ON orion_pursuit_moment (at);
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_moment_turn ON orion_pursuit_moment (turn_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_orion_pursuit_turn_end ON orion_pursuit_moment (pursuit_id, turn_no) WHERE verdict = 'turn_ended';

CREATE TABLE IF NOT EXISTS orion_pursuit_step (
    step_id           text PRIMARY KEY,
    pursuit_id        text NOT NULL,
    turn_no           integer NOT NULL,
    turn_id           text NOT NULL,
    kind              text NOT NULL CHECK (kind IN ('think', 'skill', 'try', 'helpers', 'ask', 'next_step', 'note', 'broke_my_rule')),
    words             text NOT NULL,
    because           text NOT NULL,
    expected          text,
    result            text,
    refs              text[] NOT NULL DEFAULT '{}',
    act_id            text,
    closes_step_id    text,
    closed_as         text CHECK (closed_as IN ('done', 'dropped', 'answered')),
    at                timestamptz NOT NULL,
    CONSTRAINT orion_pursuit_step_close_whole CHECK ((closes_step_id IS NULL) = (closed_as IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_orion_pursuit_step_pursuit ON orion_pursuit_step (pursuit_id, turn_no, at);

CREATE TABLE IF NOT EXISTS orion_pursuit_trail_read (
    turn_id           text NOT NULL,
    pursuit_id        text NOT NULL,
    marked            boolean NOT NULL,
    at                timestamptz NOT NULL,
    PRIMARY KEY (turn_id, pursuit_id)
);
