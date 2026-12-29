-- ORION-MIGRATION-REQUIRED-BY: orion-memory-consolidation, orion-sql-writer, orion-durable-runs, orion-hub
-- Conversation threads: one subject followed through every message that touches it.
-- Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md. Records: orion/schemas/chat_thread.py, one column a field.
-- Only additive, so the pull applies it. Grants are separate: the services' own come from
-- config/integration/postgres_table_writers.yaml, Orion's read is scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql.
--
-- Moves and tellings are only ever added. No role is given UPDATE or DELETE on them.
-- Every writer of moves first takes pg_advisory_xact_lock (orion/memory/threads/store.py, lock_moves) and holds it to the commit.
-- The number is given out before the commit, so without the lock 102 could be seen before 101.

CREATE TABLE IF NOT EXISTS chat_thread (
    thread_id    uuid PRIMARY KEY,
    title        text NOT NULL CHECK (title <> ''),
    opened_turn  text NOT NULL,                      -- chat_history_log.correlation_id
    created_at   timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_thread_move (
    move_id      uuid PRIMARY KEY,                   -- made from what the move is, so a rerun adds nothing
    seq          bigserial UNIQUE,                   -- the order they were saved in. No writer sets it
    thread_id    uuid NULL REFERENCES chat_thread,   -- NULL: Orion looked, and that part belongs to no thread
    kind         text NOT NULL CHECK (kind IN ('opens', 'adds', 'asks', 'answers', 'proposes', 'decides', 'happens', 'doubts',
                                               'cut', 'cut_cause', 'join', 'split', 'stands', 'settle', 'reopen', 'let_go', 'again', 'changed')),
    turn_id      text NULL,                          -- of a fix: the message named as the evidence. Of a place or a copy: where the words are from
    side         text NULL CHECK (side IN ('juniper', 'orion')),
    quote        text NULL,
    owed_by      text NULL CHECK (owed_by IN ('juniper', 'orion', 'other')),
    closes       boolean NULL,
    responds_to  uuid NULL,
    other_move   uuid NULL,
    other_turn   text NULL,
    other_thread uuid NULL REFERENCES chat_thread,
    source_ref   text NULL,
    because      text NULL,
    made_by      text NOT NULL CHECK (made_by IN ('keeper', 'night', 'orion', 'code')),
    by_model     text NULL,
    made_in_turn text NULL,
    fix_id       uuid NULL,
    right_place  text NULL CHECK (right_place IN ('thread', 'new', 'none', 'unsure')),
    prompted_by  uuid NULL,                          -- NULL: not known when it was made. See orion/schemas/chat_thread.py
    read_turns   jsonb NULL,                         -- []: none were printed. NULL: the list could not be read
    said_at      timestamptz NOT NULL,
    created_at   timestamptz NOT NULL,
    CONSTRAINT chat_thread_move_has_a_thread CHECK (thread_id IS NOT NULL OR (made_by = 'orion' AND kind = 'stands' AND right_place IS NOT DISTINCT FROM 'none')),
    CONSTRAINT chat_thread_move_cut_says_where CHECK (kind <> 'cut' OR right_place IS NOT NULL),
    CONSTRAINT chat_thread_move_names_the_place CHECK (right_place IS DISTINCT FROM 'thread' OR other_thread IS NOT NULL),
    CONSTRAINT chat_thread_move_fix_is_whole CHECK (made_by <> 'orion' OR (fix_id IS NOT NULL AND made_in_turn IS NOT NULL AND because IS NOT NULL)),
    CONSTRAINT chat_thread_move_only_orion_fixes CHECK (made_by = 'orion' OR fix_id IS NULL),
    CONSTRAINT chat_thread_move_who_owes CHECK ((owed_by IS NOT NULL) = (kind IN ('asks', 'proposes'))),
    CONSTRAINT chat_thread_move_code_never_closes CHECK (NOT (closes IS TRUE AND made_by = 'code'))
);
CREATE INDEX IF NOT EXISTS chat_thread_move_thread_idx ON chat_thread_move (thread_id, seq);
CREATE INDEX IF NOT EXISTS chat_thread_move_turn_idx ON chat_thread_move (turn_id);
CREATE INDEX IF NOT EXISTS chat_thread_move_fix_idx ON chat_thread_move (fix_id) WHERE fix_id IS NOT NULL;

-- Written by the night pass, which comes later. Empty until then.
CREATE TABLE IF NOT EXISTS chat_thread_telling (
    thread_id      uuid NOT NULL REFERENCES chat_thread,
    version        int NOT NULL CHECK (version >= 1),
    title          text NOT NULL,
    gist           text NOT NULL CHECK (gist <> ''),
    story          jsonb NOT NULL,
    why_now        text NOT NULL CHECK (why_now IN ('first', 'came_back', 'corrected', 'orion_asked')),
    model          text NULL,
    prompt_version text NULL,
    run_id         text NULL,
    created_at     timestamptz NOT NULL,
    PRIMARY KEY (thread_id, version)
);

-- One row for each turn looked at and read of it, so "nothing to say" is not the same as "did not run".
CREATE TABLE IF NOT EXISTS chat_thread_keep (
    turn_id        text NOT NULL,
    read_no        int NOT NULL DEFAULT 1 CHECK (read_no IN (1, 2)),   -- 2: the reply was saved after the first read
    outcome        text NOT NULL CHECK (outcome IN ('kept', 'nothing', 'failed', 'waiting', 'missed')),   -- missed: 72 hours went by and nobody read it
    attempts       int NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    refused        int NOT NULL DEFAULT 0 CHECK (refused >= 0),        -- calls the GPU pool refused. Not tries
    last_refusal   text NULL,
    asked_at       timestamptz NULL,
    shown          jsonb NULL,
    input_sha256   text NULL,
    juniper_sha256 text NULL,
    orion_sha256   text NULL,
    raw_answer     text NULL,                                           -- chat words
    dropped        jsonb NOT NULL DEFAULT '[]',                         -- chat words
    left_out       jsonb NOT NULL DEFAULT '{}',
    model          text NULL,
    prompt_version text NULL,
    latency_ms     int NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    finished_at    timestamptz NULL,
    PRIMARY KEY (turn_id, read_no),
    CONSTRAINT chat_thread_keep_finished_or_waiting CHECK ((outcome = 'waiting') = (finished_at IS NULL))
);
CREATE INDEX IF NOT EXISTS chat_thread_keep_open_idx ON chat_thread_keep (turn_id) WHERE outcome IN ('waiting', 'failed');

CREATE TABLE IF NOT EXISTS chat_thread_night (
    day            date PRIMARY KEY,
    outcome        text NOT NULL CHECK (outcome IN ('done', 'partly_read', 'failed', 'not_run')),
    turns_read     int NOT NULL DEFAULT 0,
    turns_skipped  int NOT NULL DEFAULT 0,
    moves_added    int NOT NULL DEFAULT 0,
    joins          int NOT NULL DEFAULT 0,
    joins_doubted  int NOT NULL DEFAULT 0,
    told           int NOT NULL DEFAULT 0,
    waiting        int NOT NULL DEFAULT 0,
    untold         int NOT NULL DEFAULT 0,
    checked        jsonb NOT NULL DEFAULT '[]',                         -- [{move_id, thread_id, belongs, by_model}]. Ids only
    refused        jsonb NOT NULL DEFAULT '[]',                         -- chat words
    model          text NULL,
    prompt_version text NOT NULL,
    latency_ms     int NOT NULL CHECK (latency_ms >= 0),
    finished_at    timestamptz NOT NULL
);

-- One time that threads stopped working. detail holds counts and times, never words from a chat.
CREATE TABLE IF NOT EXISTS chat_thread_outage (
    outage_id            uuid PRIMARY KEY,
    reason               text NOT NULL CHECK (reason IN ('no_receipt', 'block_unread', 'not_kept', 'too_hot')),
    started_at           timestamptz NOT NULL,
    detail               jsonb NOT NULL DEFAULT '{}',
    notified_at          timestamptz NULL,
    notice_id            text NULL,
    notify_tries         int NOT NULL DEFAULT 0 CHECK (notify_tries >= 0),
    closed_at            timestamptz NULL,
    recovery_notified_at timestamptz NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS chat_thread_outage_one_open_idx ON chat_thread_outage ((true)) WHERE closed_at IS NULL;
