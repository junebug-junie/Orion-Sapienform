-- ORION-MIGRATION-REQUIRED-BY: none No service reads or writes act_links at boot yet; add the service name when a writer loop starts querying it.
-- Layer A4 act-link table (docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md, Layer A4 / R13).
--
-- act_links: typed links between acts in grammar_acts, kept 90+ days.
--   from_act_id -> to_act_id with kind in ('caused', 'cites', 'caused_candidate').
--   * caused: parent act -> closed child act with parent_act_id set (R13: funded-but-never-closed writes no edge).
--   * cites: citing act -> cited act (from experience_use).
--   * caused_candidate: unconfirmed candidate link for later verification.
--   observed_at is when the source record became known (close time or cite time), used for replay and 90-day retention.
--   written_at is when the row was inserted into act_links.
--
-- Apply on the host when ready:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_act_links_v1.sql
-- Additive and idempotent.

CREATE TABLE IF NOT EXISTS act_links (
    from_act_id  text NOT NULL,
    to_act_id    text NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('caused', 'cites', 'caused_candidate')),
    evidence_ref text NOT NULL,
    written_by   text NOT NULL,
    observed_at  timestamptz NOT NULL,
    written_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (from_act_id, to_act_id, kind, evidence_ref),
    CHECK (from_act_id <> to_act_id)
);

CREATE INDEX IF NOT EXISTS idx_act_links_from_observed ON act_links (from_act_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_act_links_to_observed ON act_links (to_act_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_act_links_observed ON act_links (observed_at);
CREATE INDEX IF NOT EXISTS idx_act_links_kind_observed ON act_links (kind, observed_at DESC);
