-- ORION-MIGRATION-REQUIRED-BY: none view-only DROP+CREATE; deploy gate cannot detect views, so do not claim orion-hub
-- Widen eval_label_review_clear: reviewed_indexes/n + clear_ok/clear_block_reason stubs.
-- DROP+CREATE: CREATE OR REPLACE cannot insert columns mid-list.
-- Apply:
--   psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_eval_label_review_clear_v2.sql

DROP VIEW IF EXISTS eval_label_review_clear;

CREATE VIEW eval_label_review_clear AS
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
    COALESCE(a.answer_detail->'reviewed_indexes', '[]'::jsonb) AS reviewed_indexes,
    COALESCE(jsonb_array_length(COALESCE(a.answer_detail->'reviewed_indexes', '[]'::jsonb)), 0) AS reviewed_n,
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
    NULLIF(a.answer_detail->>'superseded_by_ask_id', '') AS superseded_by_ask_id,
    -- SQL cannot see committed quality / freeze match. agreed|corrected → clear_ok NULL
    -- (candidate only). Live clear / stale_list is decided in Hub overlay, not this view.
    CASE
        WHEN a.status = 'answered' AND a.answer = 'definition_rejected' THEN false
        WHEN a.status = 'answered' AND a.answer IN ('agreed', 'corrected') THEN NULL
        WHEN a.status = 'open' THEN false
        ELSE false
    END AS clear_ok,
    CASE
        WHEN a.status = 'answered' AND a.answer = 'definition_rejected' THEN 'definition_rejected'
        WHEN a.status = 'open' AND s.items_fetched_at IS NULL THEN 'items_never_fetched'
        WHEN a.status = 'open' THEN 'pending_open'
        WHEN a.status = 'expired' THEN 'expired_unanswered'
        WHEN a.status = 'answered' AND a.answer IN ('agreed', 'corrected') THEN NULL
        ELSE 'auth_or_missing'
    END AS clear_block_reason
FROM orion_ask a
LEFT JOIN eval_label_review_state s ON s.ask_id = a.ask_id
WHERE a.source_kind = 'eval_label_review';
