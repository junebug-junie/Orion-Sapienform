-- ORION-MIGRATION-REQUIRED-BY: orion-hub,orion-durable-runs
-- Code-review body-change briefs, Patch 1 (2026-12-05).
-- Design: docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md
--   (decisions 20, 23, 25).
--
-- body_change_review_event: one row per parsed round-up turn that may carry a body_change fence.
--   Hub upserts the pending row (prompt-time map snapshot + peeled fence). Durable-runs fills
--   the mirror when the brief is written (status written, payload_json, written_at, brief_id).
--   turn_id is the primary key: a second write of the same turn is the same row.
--   brief_id stays null until the dig write succeeds (rb:<pr>:<hash10> of turn_id).
--   status: pending (Hub stored the fence) | written (ledger line is live) | failed.
--   prompt_body_map / prompt_organ_ids / prompt_files / mapped_head_sha: the map and the
--     file list Hub showed Orion, frozen at prompt time. Fence organs and pr_diff refs are
--     judged against that snapshot, not a later push.
--   atlas_unavailable: the atlas read failed for a file list that was shown.
--     A missing file list leaves this false and prompt_files null. It is not a refused brief.
--   reason: why a row failed, or why a written brief kept impact null (fence or claim check).
--     denylist_unreadable is the personal-terms file. review_brief_refused is the brief text.
--     prompt_files_empty is an empty fetch. No DELETE. A review before
--     2026-12-06T00:00:00+00:00 is not inserted. Absence before that is the ledger start.
--   fence_json: the peeled body_change block. payload_json: the completed brief mirror.
--   occurred_at: when the round-up answer happened. written_at: when the brief landed.
--
-- Additive only. Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_body_change_review_event_v1.sql
-- Rollback (additive): DROP TABLE body_change_review_event;

CREATE TABLE IF NOT EXISTS body_change_review_event (
    turn_id TEXT PRIMARY KEY,
    brief_id TEXT,
    pr_number INTEGER NOT NULL,
    thread_id TEXT NOT NULL,
    roundup_id TEXT,
    round_index INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    correlation_id TEXT,
    mapped_head_sha TEXT,
    prompt_body_map JSONB,
    prompt_organ_ids JSONB,
    prompt_files JSONB,
    atlas_unavailable BOOLEAN NOT NULL DEFAULT false,
    reason TEXT,
    fence_json JSONB,
    payload_json JSONB,
    written_at TIMESTAMPTZ,
    occurred_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS body_change_review_event_pr_idx ON body_change_review_event (pr_number);
CREATE INDEX IF NOT EXISTS body_change_review_event_status_idx ON body_change_review_event (status);
CREATE INDEX IF NOT EXISTS body_change_review_event_occurred_idx ON body_change_review_event (occurred_at);

-- CREATE TABLE IF NOT EXISTS does not add columns to a table that already exists.
-- These are no-ops when the CREATE above just made the columns.
ALTER TABLE body_change_review_event ADD COLUMN IF NOT EXISTS prompt_files JSONB;
ALTER TABLE body_change_review_event ADD COLUMN IF NOT EXISTS atlas_unavailable BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE body_change_review_event ADD COLUMN IF NOT EXISTS reason TEXT;
