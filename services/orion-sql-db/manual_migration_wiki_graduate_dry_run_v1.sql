-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Scratch wiki Swing 6: graduation dry-run ladder. No page text.
-- Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 6)
-- Apply stays off. This table stores slug, counts, ids, and the night flags.
-- Orion's read access (orion_readonly) lives in the sibling file
--   scripts/sql/2026-12-31_grant_orion_readonly_wiki_graduate_dry_run.sql.
-- Additive only.

CREATE TABLE IF NOT EXISTS wiki_graduate_dry_run (
    run_date               date NOT NULL,
    slug                   text NOT NULL,
    status                 text NOT NULL,
    spoke_opens            integer NOT NULL,
    opens                  integer NOT NULL DEFAULT 0,
    turn_ids               text NOT NULL DEFAULT '',
    missing_links          text NOT NULL DEFAULT '',
    lint_ok                boolean NOT NULL DEFAULT false,
    eligible               boolean NOT NULL DEFAULT false,
    joined                 integer NOT NULL DEFAULT 0,
    hub_orion_with_prompt  integer NOT NULL DEFAULT 0,
    wiki_opens             integer NOT NULL DEFAULT 0,
    wiki_opens_not_spoke   integer NOT NULL DEFAULT 0,
    wiki_unreadable        boolean NOT NULL DEFAULT false,
    denylist_unreadable    boolean NOT NULL DEFAULT false,
    computed_at            timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_date, slug)
);

CREATE INDEX IF NOT EXISTS idx_wiki_graduate_dry_run_eligible ON wiki_graduate_dry_run (run_date, eligible);
