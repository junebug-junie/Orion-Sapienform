-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub, orion-durable-runs, orion-harness-governor
-- The life of a want (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md, PR #5908).
--
-- orion_want_event: three added columns, and both CHECKs widened for held, rested, waiting, trying, still_open and met. No row changes. Every
--   row there today satisfies the wider rules, so adding them back scans a small table once and refuses nothing.
-- orion_want_touch: one record that points at something a held want is about. One row per want and record.
-- orion_want_touch_mark: Orion's own word on a touch (about this want, or not). Insert-only; the newest counts.
--   With want_id and record_ref it is a link Orion made to a record nothing had linked.
-- orion_want_offer: one time a held want was offered to Prime, because of a touch or because its plan came due.
-- orion_project.from_want_id: the want a project was opened from (dig project open --from <want_id>).
--
-- Writers: orion-sql-writer (events, marks, projects), orion-durable-runs (touches, offers).
-- Readers: dig want (orion_readonly), Hub's wants card, orion-durable-runs.
--
-- RUN BY HAND, with Juniper's yes. The two DROP CONSTRAINT lines are outside the post-pull auto-apply list, so the pull
-- refuses this file, and holds the services above and any later migration until it is applied:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_orion_want_life_v1.sql
-- Then the read grant: scripts/sql/2026-12-24_grant_orion_readonly_orion_want_life.sql
-- Safe to run again. Rollback: manual_migration_orion_want_life_v1_rollback.sql.

BEGIN;

ALTER TABLE orion_want_event
    ADD COLUMN IF NOT EXISTS about text[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS wait_for text,
    ADD COLUMN IF NOT EXISTS expect text;

ALTER TABLE orion_want_event DROP CONSTRAINT IF EXISTS orion_want_event_action_ck;
ALTER TABLE orion_want_event ADD CONSTRAINT orion_want_event_action_ck
    CHECK (action IN ('spoke', 'changed', 'dropped', 'held', 'rested', 'waiting', 'trying', 'still_open', 'met'));
ALTER TABLE orion_want_event DROP CONSTRAINT IF EXISTS orion_want_event_status_ck;
ALTER TABLE orion_want_event ADD CONSTRAINT orion_want_event_status_ck
    CHECK (status IN ('active', 'dropped', 'met'));

CREATE TABLE IF NOT EXISTS orion_want_touch (
    touch_id    text PRIMARY KEY,                    -- 'wanttouch_' + first 12 hex of sha256(want_id|record_ref)
    want_id     text NOT NULL,
    record_ref  text NOT NULL,                       -- the record that points at the anchor
    anchor_ref  text NOT NULL,                       -- what the want is about, by the exact id that matched
    kind        text NOT NULL,
    label       text NOT NULL DEFAULT '',
    touched_at  timestamptz NOT NULL,                -- when it was lived
    written_at  timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT orion_want_touch_once UNIQUE (want_id, record_ref)
);
CREATE INDEX IF NOT EXISTS idx_orion_want_touch_want ON orion_want_touch (want_id, touched_at);

CREATE TABLE IF NOT EXISTS orion_want_touch_mark (
    mark_id     text PRIMARY KEY,
    touch_id    text NOT NULL,
    about_this  boolean NOT NULL,
    want_id     text,
    record_ref  text,
    at          timestamptz NOT NULL,
    turn_corr   text NOT NULL,
    stored_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_orion_want_touch_mark_touch ON orion_want_touch_mark (touch_id, stored_at);
CREATE INDEX IF NOT EXISTS idx_orion_want_touch_mark_want ON orion_want_touch_mark (want_id) WHERE want_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS orion_want_offer (
    offer_id    text PRIMARY KEY,                    -- 'wantoffer_' + 12 hex
    want_id     text NOT NULL,
    reason      text NOT NULL,
    touch_ids   text[] NOT NULL DEFAULT '{}',
    label       text NOT NULL DEFAULT '',
    offered_at  timestamptz NOT NULL,
    CONSTRAINT orion_want_offer_reason_ck CHECK (reason IN ('touch', 'plan'))
);
CREATE INDEX IF NOT EXISTS idx_orion_want_offer_want ON orion_want_offer (want_id, offered_at);

ALTER TABLE orion_project ADD COLUMN IF NOT EXISTS from_want_id text;

COMMIT;
