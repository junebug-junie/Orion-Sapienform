-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub
-- One belief per person per camera visit, Juniper's checks of them, and corrections Orion reads (issue #5788).
-- Design: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md
--
-- vision_visit_belief       written by orion-sql-writer (app/vision_belief.py). shadow = true: never told to Orion as a name.
-- vision_belief_check       a sitting: visits picked at random, checked by Juniper in the Hub.
-- vision_name_correction    written by orion-hub when she says a name was wrong. Read into Orion's turns.
-- Additive. Rollback: DROP the three tables (needs Juniper's yes once they hold answers).

CREATE TABLE IF NOT EXISTS vision_visit_belief (
    belief_id     TEXT PRIMARY KEY,
    visit_id      TEXT NOT NULL,
    visit_kind    TEXT NOT NULL CHECK (visit_kind IN ('story', 'room')),
    stream_id     TEXT NOT NULL,
    crop_ids      TEXT[] NOT NULL DEFAULT '{}',
    faces         INTEGER NOT NULL DEFAULT 0,
    answer_kind   TEXT NOT NULL CHECK (answer_kind IN ('known', 'familiar', 'new', 'unclear')),
    person_label  TEXT,
    probability   REAL,
    top_clue      TEXT,
    clues         JSONB NOT NULL DEFAULT '{}',
    camera_share  REAL,
    model_version TEXT NOT NULL,
    shadow        BOOLEAN NOT NULL DEFAULT TRUE,
    started_at    TIMESTAMPTZ NOT NULL,
    ended_at      TIMESTAMPTZ NOT NULL,
    decided_at    TIMESTAMPTZ NOT NULL,
    revoked_at    TIMESTAMPTZ,
    CONSTRAINT vision_visit_belief_known_has_clue CHECK (answer_kind <> 'known' OR (top_clue IS NOT NULL AND person_label IS NOT NULL)),
    CONSTRAINT vision_visit_belief_unclear_has_no_number CHECK (answer_kind <> 'unclear' OR probability IS NULL)
);
CREATE INDEX IF NOT EXISTS vision_visit_belief_visit_idx ON vision_visit_belief (visit_id);
CREATE INDEX IF NOT EXISTS vision_visit_belief_stream_ended_idx ON vision_visit_belief (stream_id, ended_at DESC);

CREATE TABLE IF NOT EXISTS vision_belief_check (
    check_id      TEXT PRIMARY KEY,
    sitting_id    TEXT NOT NULL,
    source        TEXT NOT NULL CHECK (source IN ('belief', 'body_join')),
    belief_id     TEXT,
    individual_id TEXT,
    stream_id     TEXT NOT NULL,
    clue          TEXT NOT NULL,
    said_label    TEXT NOT NULL,
    was_told      BOOLEAN NOT NULL,
    crop_ids      TEXT[] NOT NULL DEFAULT '{}',
    model_version TEXT,
    seen_at       TIMESTAMPTZ NOT NULL,
    picked_at     TIMESTAMPTZ NOT NULL,
    verdict       TEXT CHECK (verdict IN ('right', 'wrong', 'unsure')),
    true_label    TEXT,
    answered_at   TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS vision_belief_check_sitting_idx ON vision_belief_check (sitting_id);

CREATE TABLE IF NOT EXISTS vision_name_correction (
    correction_id TEXT PRIMARY KEY,
    check_id      TEXT NOT NULL,
    stream_id     TEXT NOT NULL,
    said_label    TEXT NOT NULL,
    true_label    TEXT,
    was_told      BOOLEAN NOT NULL,
    seen_at       TIMESTAMPTZ NOT NULL,
    corrected_at  TIMESTAMPTZ NOT NULL,
    withdrawn_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS vision_name_correction_corrected_idx ON vision_name_correction (corrected_at DESC);
