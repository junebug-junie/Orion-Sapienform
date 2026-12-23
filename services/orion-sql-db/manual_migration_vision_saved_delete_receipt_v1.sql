-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- A receipt for every delete of saved pictures of people (issue #5753, PR #5838).
--
-- One row per delete that got as far as asking for files to be removed: Juniper's Delete button ('hub') or
-- the per-camera expiry ('expiry'). Written BEFORE any file goes, closed in the same transaction as the rows.
--   started   still running, or the writer died part way: some files may be gone, the rows are still there
--   done      files and rows are gone
--   not_done  refused after it started (see error): the rows are still there, some files may be gone
-- A request refused before that point (busy, not found, a missing grant) removed nothing and leaves no receipt.
--
-- It holds no picture, vector, name, list of pictures or time of day: those would rebuild when the person was there.
-- The expiry works in whole UTC days for the same reason, or its own started_at would give the moment away.
-- Writer: services/orion-sql-writer/app/vision_saved_delete.py, which deletes nothing when it cannot write here.
-- Safe for the post-pull auto-apply: a new table and an index on that new table only.
-- Rollback (additive; the delete then refuses with missing_table): DROP TABLE vision_saved_delete_receipt;

CREATE TABLE IF NOT EXISTS vision_saved_delete_receipt (
    receipt_id     TEXT PRIMARY KEY,
    started_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at    TIMESTAMPTZ,
    asked_by       TEXT NOT NULL CHECK (asked_by IN ('hub', 'expiry')),
    scope          TEXT NOT NULL,                  -- crop | individual | person, or camera for the expiry
    target_id      TEXT NOT NULL,                  -- the opaque id asked for; the camera for the expiry
    streams        TEXT[] NOT NULL DEFAULT '{}',   -- cameras the pictures came from
    first_day      DATE,                           -- UTC day the oldest of them was taken
    last_day       DATE,                           -- UTC day the newest was taken
    crops          INTEGER NOT NULL DEFAULT 0,     -- the counts are what was deleted, so 0 until done
    pictures       INTEGER NOT NULL DEFAULT 0,
    face_vectors   INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'started' CHECK (status IN ('started', 'done', 'not_done')),
    error          TEXT
);
CREATE INDEX IF NOT EXISTS vision_saved_delete_receipt_started_idx
    ON vision_saved_delete_receipt (started_at DESC);
