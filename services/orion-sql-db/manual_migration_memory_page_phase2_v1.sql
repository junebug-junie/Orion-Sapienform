-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-hub, orion-recall
-- Core memory Phase 2 (Swing 5): read ledger, concept-page status, and birth dry-run table.
-- Specs:
--   docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md
--   docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 5)
--
-- memory_page_read: one row per page/memory lookup (dig.page, dig.pages, dig.know, dig.wiki,
--   dig.wiki.list, prompt_slot). Zero-hit dig.know misses keep concept_id NULL.
-- memory_page_status: archive marker for guarded concept pages (active | archived). Core pages
--   (page:juniper, page:origin, page:lately, page:anchor) are never archived.
-- memory_page_birth_dry_run: nightly dry-run ladder per referent key (ids and counts only, no text).
-- Orion's read access (orion_readonly) lives in the sibling file
--   scripts/sql/2026-12-31_grant_orion_readonly_memory_page_phase2.sql.
-- Additive only.

CREATE TABLE IF NOT EXISTS memory_page_read (
    read_id      text PRIMARY KEY,
    concept_id   text,
    version      integer,
    turn_id      text,
    read_at      timestamptz NOT NULL DEFAULT now(),
    source_kind  text NOT NULL,
    ref_id       text
);

CREATE INDEX IF NOT EXISTS idx_memory_page_read_concept ON memory_page_read (concept_id, read_at);
CREATE INDEX IF NOT EXISTS idx_memory_page_read_turn ON memory_page_read (turn_id);
CREATE INDEX IF NOT EXISTS idx_memory_page_read_source ON memory_page_read (source_kind, read_at);

CREATE TABLE IF NOT EXISTS memory_page_status (
    concept_id     text PRIMARY KEY,
    status         text NOT NULL DEFAULT 'active',
    archived_at    timestamptz,
    restored_at    timestamptz,
    status_reason  text
);

CREATE TABLE IF NOT EXISTS memory_page_birth_dry_run (
    run_date             date NOT NULL,
    referent_key         text NOT NULL,
    all_hub_turns        integer NOT NULL,
    juniper_spoke_turns  integer NOT NULL,
    distinct_memories    integer NOT NULL,
    denylist_hit         boolean NOT NULL DEFAULT false,
    scratch_collision    boolean NOT NULL DEFAULT false,
    eligible             boolean NOT NULL DEFAULT false,
    computed_at          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_date, referent_key)
);

CREATE INDEX IF NOT EXISTS idx_memory_page_birth_dry_run_eligible ON memory_page_birth_dry_run (run_date, eligible);
