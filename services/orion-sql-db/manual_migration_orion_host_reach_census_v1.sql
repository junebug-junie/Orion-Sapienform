-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Live host_reach census (safe-sandbox D3, 2026-12-04). Host census-YYYY-MM-DD.jsonl
-- under /mnt/storage-warm/orion-record is the copy of record; this table is for queries.
-- Additive only.

CREATE TABLE IF NOT EXISTS orion_host_reach_census (
    row_id           text PRIMARY KEY,
    run_id           text NOT NULL,
    run_at           timestamptz NOT NULL,
    status           text NOT NULL,
    error            text NOT NULL DEFAULT '',
    container        text NOT NULL DEFAULT '',
    service          text NOT NULL DEFAULT '',
    compose_key      text NOT NULL DEFAULT '',
    reason           text NOT NULL DEFAULT '',
    registry_status  text NOT NULL DEFAULT '',
    matched_registry_reason text NOT NULL DEFAULT '',
    drift            boolean NOT NULL DEFAULT false,
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_orion_host_reach_census_run_at ON orion_host_reach_census (run_at);
CREATE INDEX IF NOT EXISTS idx_orion_host_reach_census_run_id ON orion_host_reach_census (run_id);
CREATE INDEX IF NOT EXISTS idx_orion_host_reach_census_drift ON orion_host_reach_census (drift);
