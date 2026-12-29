-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub
-- A sitting can name single pictures, and can ask "who is this?" about a visit no camera could name.
-- Design: docs/superpowers/specs/2026-12-29-recognize-anyone-wrapup-contract.md
--
-- vision_who_card          a visit without a name, picked for a sitting. Never counted by the gate (orion/vision/belief_gate.py):
--                          no name was said, so nothing can be right or wrong, and no correction is written.
-- vision_picture_answer    who is in ONE picture, on a card of either kind (card_id = vision_belief_check.check_id or
--                          vision_who_card.card_id). true_label NULL: somebody she does not know, or cannot tell (see answer).
-- Both written by orion-hub, read by orion-sql-writer into the albums. Additive.
-- Rollback: DROP both tables (needs Juniper's yes once they hold answers).

CREATE TABLE IF NOT EXISTS vision_who_card (
    card_id       TEXT PRIMARY KEY,
    sitting_id    TEXT NOT NULL,
    belief_id     TEXT NOT NULL,
    stream_id     TEXT NOT NULL,
    why           TEXT NOT NULL CHECK (why IN ('near_miss', 'familiar')),
    nearest_label TEXT,
    best          REAL,
    crop_ids      TEXT[] NOT NULL DEFAULT '{}',
    seen_at       TIMESTAMPTZ NOT NULL,
    picked_at     TIMESTAMPTZ NOT NULL,
    answer        TEXT CHECK (answer IN ('named', 'stranger', 'unsure', 'mixed')),
    true_label    TEXT,
    answered_at   TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS vision_who_card_sitting_idx ON vision_who_card (sitting_id);
CREATE INDEX IF NOT EXISTS vision_who_card_belief_idx ON vision_who_card (belief_id);

CREATE TABLE IF NOT EXISTS vision_picture_answer (
    card_id       TEXT NOT NULL,
    crop_id       TEXT NOT NULL,
    answer        TEXT NOT NULL CHECK (answer IN ('named', 'stranger', 'unsure')),
    true_label    TEXT,
    answered_at   TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (card_id, crop_id)
);
CREATE INDEX IF NOT EXISTS vision_picture_answer_crop_idx ON vision_picture_answer (crop_id);
