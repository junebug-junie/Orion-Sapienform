-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Eval label review ask (Patch 1): Juniper spot-checks blind habit labels in Hub.
-- Spec: docs/superpowers/specs/2026-12-06-eval-label-review-ask-design.md
--
-- Reuses orion_ask (source_kind = 'eval_label_review', source_ref = 'voice_mirror:<sample_sha256>').
-- Item meta (no reply text) lives here so Hub needs no ~/.orion mount.
--
-- Apply:
--   psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_eval_label_review_v1.sql
-- Then the readonly view grant (hand-applied, like other grants):
--   scripts/sql/2026-12-06_grant_orion_readonly_eval_label_review_clear.sql

CREATE TABLE IF NOT EXISTS eval_label_review_state (
    ask_id            TEXT PRIMARY KEY REFERENCES orion_ask(ask_id) ON DELETE CASCADE,
    producer          TEXT NOT NULL,
    sample_sha256     TEXT NOT NULL,
    habit             TEXT NOT NULL,
    list_sha256       TEXT NOT NULL,
    window_start      TIMESTAMPTZ NOT NULL,
    window_end        TIMESTAMPTZ NOT NULL,
    min_reply_chars   INT NOT NULL DEFAULT 200,
    review_token      TEXT,
    items_fetched_at  TIMESTAMPTZ,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_label_review_item (
    ask_id              TEXT NOT NULL REFERENCES orion_ask(ask_id) ON DELETE CASCADE,
    item_index          INT NOT NULL CHECK (item_index >= 1),
    correlation_id      TEXT NOT NULL,
    habit               TEXT NOT NULL,
    labeler_says        BOOLEAN NOT NULL,
    certainty           DOUBLE PRECISION,
    response_identity   TEXT,
    response_sha256     TEXT,
    PRIMARY KEY (ask_id, item_index)
);

CREATE INDEX IF NOT EXISTS eval_label_review_item_corr_idx
    ON eval_label_review_item (correlation_id);

-- Narrow inspection surface for Orion (no reply text). clear_ok / clear_block_reason
-- are filled by Hub when serving rates; the view exposes ask audit columns.
CREATE OR REPLACE VIEW eval_label_review_clear AS
SELECT
    a.ask_id,
    a.status,
    a.source_ref,
    s.habit,
    s.sample_sha256,
    s.list_sha256,
    a.answer AS verdict,
    COALESCE(
        (SELECT jsonb_agg(d->>'correlation_id' ORDER BY (d->>'index')::int)
         FROM jsonb_array_elements(COALESCE(a.answer_detail->'disagreed', '[]'::jsonb)) AS d),
        '[]'::jsonb
    ) AS disagreed_correlation_ids,
    COALESCE(jsonb_array_length(COALESCE(a.answer_detail->'disagreed', '[]'::jsonb)), 0) AS disagreed_n,
    NULLIF(TRIM(COALESCE(a.answer_detail->>'reason', '')), '') AS reason,
    s.items_fetched_at,
    CASE
        WHEN a.answer_detail ? 'submitted_at'
            THEN (a.answer_detail->>'submitted_at')::timestamptz
        ELSE a.answered_at
    END AS submitted_at,
    CASE
        WHEN a.answer_detail ? 'fetch_to_submit_sec'
            THEN (a.answer_detail->>'fetch_to_submit_sec')::double precision
        ELSE NULL
    END AS fetch_to_submit_sec,
    a.answered_at,
    a.expires_at,
    a.created_at,
    NULLIF(a.answer_detail->>'superseded_by_ask_id', '') AS superseded_by_ask_id
FROM orion_ask a
LEFT JOIN eval_label_review_state s ON s.ask_id = a.ask_id
WHERE a.source_kind = 'eval_label_review';
