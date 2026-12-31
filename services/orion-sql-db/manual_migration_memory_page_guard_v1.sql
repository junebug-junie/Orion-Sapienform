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
-- memory_page_fold_attempt: one row per real fold attempt that tried the LLM call (folded, rejected,
--   llm_failed, publish_failed, error). error_kinds holds the check's error kinds only (never page text), so a
--   night rejected for a dropped pinned quote reads 'dropped_pinned_quote' here and has no guard row.
--   Writer and reader: orion-durable-runs (ATTEMPT_INSERT_SQL; ATTEMPTS_TODAY_SQL restores the day's
--   attempt budget after a restart).
--   error_kinds may also hold 'her_words_unreadable': the read of her verified quotes failed and the pin
--   fell back to pinning every quote a source holds that night.
-- memory_page_fold_tick: the nightly loop's heartbeat. One row per page, Denver day and decision (every
--   tick, attempt or not), first/last time and count. notes: the latest tick's notes (pinned_without_veto_valve:
--   the pin is on and memory_page_veto does not exist; no_bus etc. on a not_started row when the folders never
--   started). Writer: orion-durable-runs (TICK_UPSERT_SQL).
-- Orion's read access (orion_readonly) is a separate hand-applied file, since GRANT is not on the
--   post-pull auto-apply allowlist: scripts/sql/2026-12-01_grant_orion_readonly_memory_page_guard.sql.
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

CREATE TABLE IF NOT EXISTS memory_page_fold_attempt (
    attempt_id     text PRIMARY KEY,
    concept_id     text NOT NULL,
    attempted_at   timestamptz NOT NULL,
    local_date     date NOT NULL,
    decision       text NOT NULL,
    error_kinds    text[] NOT NULL DEFAULT '{}',
    pinned_quotes  integer NOT NULL DEFAULT 0,
    pins_dropped   integer NOT NULL DEFAULT 0,
    version        integer
);
CREATE INDEX IF NOT EXISTS idx_memory_page_fold_attempt_day ON memory_page_fold_attempt (concept_id, local_date);

CREATE TABLE IF NOT EXISTS memory_page_fold_tick (
    concept_id  text NOT NULL,
    local_date  date NOT NULL,
    decision    text NOT NULL,
    first_at    timestamptz NOT NULL,
    last_at     timestamptz NOT NULL,
    ticks       integer NOT NULL DEFAULT 1,
    notes       text[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (concept_id, local_date, decision)
);
