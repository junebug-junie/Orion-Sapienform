-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-durable-runs
-- Core memory pages: Juniper's per-claim veto (issue #3588, spec "Vetoes attach to the claim").
-- Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md.
--
-- memory_page_veto: one row per vetoed claim (a page sentence) or vetoed quote of Juniper's words.
--   Writer: the Hub page view (services/orion-hub/scripts/memory_page_routes.py). Reader: orion-durable-runs'
--   nightly fold (orion/memory/pages/guard_sql.py VETO_SQL), which rejects a page that says a vetoed claim
--   again (one sentence holding 75% of its words outside quotes) or holds a vetoed quote. claim is the sentence as shown (cites removed); refs its
--   cites; quote is set only on a quote veto. Undo sets revoked_at (never deleted).
-- Additive only.

CREATE TABLE IF NOT EXISTS memory_page_veto (
    veto_id         text PRIMARY KEY,
    concept_id      text NOT NULL,
    version         integer NOT NULL,
    sentence_index  integer NOT NULL,
    claim           text NOT NULL,
    refs            text[] NOT NULL DEFAULT '{}',
    quote           text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    revoked_at      timestamptz
);
CREATE INDEX IF NOT EXISTS idx_memory_page_veto_concept ON memory_page_veto (concept_id, created_at);
