-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-hub
-- Core memory pages: flattening guard (issue #3553) and the review marker it anchors on (#3588).
-- Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md, "Flattening guard".
--
-- memory_page_fold_guard: one row per core-page version (self_concept_history concept_id 'page:<slug>').
--   Writer: orion-durable-runs right after it publishes the version (app/core_page_fold.py). Flags, not
--   gates: a flagged version is still the live page. detail holds refs and sentence indexes, no page text.
-- memory_page_review: one row each time Juniper reviews a page version in the Hub page view. The newest
--   review of a page is the guard's fixed anchor; with none, the anchor is the page's first version.
--   Reader: orion-durable-runs (orion/memory/pages/guard_sql.py REVIEWED_SQL). Writer: Hub page view.
-- Additive only.

CREATE TABLE IF NOT EXISTS memory_page_fold_guard (
    concept_id              text NOT NULL,
    version                 integer NOT NULL,
    entry_id                text,
    flags                   text[] NOT NULL DEFAULT '{}',
    prev_version            integer,
    fixed_anchor_version    integer,
    fixed_anchor_kind       text,
    rolling_anchor_version  integer,
    detail                  jsonb NOT NULL,
    guard_version           integer NOT NULL,
    computed_at             timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (concept_id, version)
);

CREATE TABLE IF NOT EXISTS memory_page_review (
    review_id    text PRIMARY KEY,
    concept_id   text NOT NULL,
    version      integer NOT NULL,
    reviewed_at  timestamptz NOT NULL DEFAULT now(),
    reviewer     text NOT NULL DEFAULT 'juniper'
);
CREATE INDEX IF NOT EXISTS idx_memory_page_review_concept ON memory_page_review (concept_id, reviewed_at);
