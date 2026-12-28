-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Wonder sittings (docs/superpowers/specs/2026-12-25-orion-wonders-design.md).
-- Writer: orion-hub. Grants are separate files; this auto-apply list takes no GRANT.
CREATE TABLE IF NOT EXISTS wonder_thread (
    thread_id text PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('question', 'experiment')),
    words text NOT NULL,
    words_by text NOT NULL CHECK (words_by IN ('juniper', 'orion', 'session')),
    status text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resting', 'closed')),
    rest_until timestamptz,
    from_sitting text,
    opened_at timestamptz NOT NULL DEFAULT now(),
    closed_at timestamptz
);
CREATE TABLE IF NOT EXISTS wonder_sitting (
    sitting_id text PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('open_out', 'take_a_stand')),
    offered jsonb NOT NULL,
    thread_id text REFERENCES wonder_thread,
    queued_at timestamptz NOT NULL,
    started_at timestamptz,
    finished_at timestamptz,
    outcome text CHECK (outcome IN ('page', 'stand', 'not_yet', 'declined', 'gave_up_waiting', 'failed')),
    outcome_reason text,
    ready boolean NOT NULL DEFAULT false,
    made_want_id text,
    made_concern_id text,
    asked_id text,
    surprise_ref text,
    challenge_id text,
    hands jsonb NOT NULL DEFAULT '[]',
    unreadable jsonb NOT NULL DEFAULT '{}',
    served_model text
);
CREATE TABLE IF NOT EXISTS wonder_turn (
    sitting_id text NOT NULL REFERENCES wonder_sitting,
    n int NOT NULL,
    shown text NOT NULL,
    reply text NOT NULL,
    at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (sitting_id, n)
);
CREATE TABLE IF NOT EXISTS wonder_page (
    page_id text PRIMARY KEY,
    thread_id text NOT NULL REFERENCES wonder_thread,
    sitting_id text NOT NULL UNIQUE REFERENCES wonder_sitting,
    words text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    withdrawn_at timestamptz
);
CREATE TABLE IF NOT EXISTS wonder_stand (
    stand_id text NOT NULL,
    version int NOT NULL,
    thread_id text NOT NULL REFERENCES wonder_thread,
    sitting_id text NOT NULL REFERENCES wonder_sitting,
    move text NOT NULL CHECK (move IN ('first', 'keep', 'change', 'let_go')),
    holds text NOT NULL,
    because text,
    so text,
    would_change_it text,
    why_moved text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stand_id, version)
);
CREATE TABLE IF NOT EXISTS wonder_meeting (
    stand_id text NOT NULL,
    version int NOT NULL,
    sitting_id text NOT NULL REFERENCES wonder_sitting,
    choice_id text NOT NULL,
    orion_says text NOT NULL CHECK (orion_says IN ('fits', 'against', 'nothing_to_do_with_it')),
    second_reading text CHECK (second_reading IN ('fits', 'against', 'nothing_to_do_with_it')),
    PRIMARY KEY (sitting_id, stand_id, version, choice_id),
    FOREIGN KEY (stand_id, version) REFERENCES wonder_stand
);
CREATE TABLE IF NOT EXISTS wonder_line_state (
    id int PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    state text NOT NULL,
    at timestamptz NOT NULL DEFAULT now()
);
