-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs, orion-hub
-- Someone Orion opened (2026-12-31). Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, sections 2, 3 and 5.
--
-- 1. person: Orion may open a row. status 'met' is such a row: every reader of the people the cameras and Juniper named asks for
--    'active', or leaves 'met' out. What they are called is in said_name and never in display_name, so a name typed on a camera card can
--    never join somebody Orion opened, and the other way round.
-- 2. person_link gains the kinds handle and login (referent was there) with no change to the table: source_kind has no CHECK.
-- 3. orion_someone_event: insert-only, one row per act, written by orion-sql-writer from orion:dig:someone.
-- 4. orion_someone_offer: written by orion-durable-runs (app/someone_life.py), one row per line that Prime was offered about somebody.
-- 5. person_join: insert-only, what Juniper said on the People page about two people being one or two, written by Hub (people_routes.py).
--    With Orion's own "same" and "apart" it is what person.merged_into is worked out from (orion/someone/groups.py). moved_facts: what she
--    had told about the one joined, which moved to the one kept, so that it can go back. 'on_record' (orion-sql-writer): two that were joined
--    before this table was there.
--
-- Additive only. Rollback: manual_migration_orion_someone_v1_rollback.sql
ALTER TABLE person ADD COLUMN IF NOT EXISTS kind TEXT;
ALTER TABLE person ADD COLUMN IF NOT EXISTS opened_by TEXT;
ALTER TABLE person ADD COLUMN IF NOT EXISTS opened_from TEXT;
ALTER TABLE person ADD COLUMN IF NOT EXISTS said_name TEXT;

CREATE TABLE IF NOT EXISTS orion_someone_event (
    event_id         TEXT PRIMARY KEY,
    person_id        TEXT NOT NULL,
    action           TEXT NOT NULL CHECK (action IN ('open', 'same', 'apart', 'matters', 'changed', 'let_go', 'still', 'looked', 'did_not_survive', 'asked', 'answered')),
    because          TEXT NOT NULL DEFAULT '',
    cites            JSONB NOT NULL DEFAULT '[]',
    at               TIMESTAMPTZ NOT NULL,
    turn_corr        TEXT NOT NULL DEFAULT '',
    person_kind      TEXT CHECK (person_kind IN ('human', 'ai', 'not_known')),
    said_name        TEXT,
    known_through    TEXT,
    road_kind        TEXT CHECK (road_kind IN ('handle', 'login', 'referent')),
    road_ref         TEXT,
    other_person_id  TEXT,
    said_by          TEXT,
    look_on          TIMESTAMPTZ,
    owes             TEXT CHECK (owes IN ('them', 'orion')),
    open_kind        TEXT CHECK (open_kind IN ('question', 'promise', 'correction')),
    words            TEXT,
    closes_event_id  TEXT,
    refused          TEXT,
    stored_at        TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS idx_orion_someone_event_person ON orion_someone_event (person_id, stored_at);
CREATE INDEX IF NOT EXISTS idx_orion_someone_event_turn ON orion_someone_event (turn_corr);

CREATE TABLE IF NOT EXISTS orion_someone_offer (
    offer_id     TEXT PRIMARY KEY,
    person_id    TEXT,
    speaker      TEXT,
    reason       TEXT NOT NULL CHECK (reason IN ('ruling', 'answer', 'review', 'exchange')),
    cause_ref    TEXT NOT NULL,
    label        TEXT NOT NULL,
    offered_at   TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orion_someone_offer_person ON orion_someone_offer (person_id, offered_at);
CREATE INDEX IF NOT EXISTS idx_orion_someone_offer_at ON orion_someone_offer (offered_at);

CREATE TABLE IF NOT EXISTS person_join (
    join_id          TEXT PRIMARY KEY,
    person_id        TEXT NOT NULL,
    other_person_id  TEXT NOT NULL,
    same             BOOLEAN NOT NULL,
    said_by          TEXT NOT NULL CHECK (said_by IN ('juniper', 'on_record')),
    moved_facts      TEXT[] NOT NULL DEFAULT '{}',
    at               TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
