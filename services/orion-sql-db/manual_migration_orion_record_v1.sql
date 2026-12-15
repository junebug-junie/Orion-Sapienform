-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Docker door record mirror (safe-sandbox A2, 2026-12-03). Host JSONL under
-- /mnt/storage-warm/orion-record is the copy of record; these tables are for queries.
-- Additive only. D3 census table: manual_migration_orion_host_reach_census_v1.sql.

CREATE TABLE IF NOT EXISTS orion_docker_call (
    call_id         text PRIMARY KEY,
    ts              timestamptz NOT NULL,
    method          text NOT NULL DEFAULT '',
    path            text NOT NULL DEFAULT '',
    target          text NOT NULL DEFAULT '',
    exec_cmd        jsonb,
    exec_user       text NOT NULL DEFAULT '',
    decision        text NOT NULL,
    reason          text NOT NULL DEFAULT '',
    caller          text NOT NULL DEFAULT '',
    claimed_turn    text NOT NULL DEFAULT '',
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_orion_docker_call_ts ON orion_docker_call (ts);
CREATE INDEX IF NOT EXISTS idx_orion_docker_call_turn ON orion_docker_call (claimed_turn);
CREATE INDEX IF NOT EXISTS idx_orion_docker_call_decision ON orion_docker_call (decision);

CREATE TABLE IF NOT EXISTS orion_turn_step (
    correlation_id  text NOT NULL,
    step_index      integer NOT NULL,
    kind            text NOT NULL DEFAULT 'step',
    summary         text NOT NULL DEFAULT '',
    step            jsonb NOT NULL,
    recorded_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (correlation_id, step_index)
);
CREATE INDEX IF NOT EXISTS idx_orion_turn_step_recorded ON orion_turn_step (recorded_at);
