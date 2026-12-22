-- ORION-MIGRATION-REQUIRED-BY: orion-explorer
-- The explorers' ledger: work, chains, findings and possible links (issue #5157, tasks C7, C10, C11).
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections 5 to 7. Schema: orion/schemas/exploration.py.
-- orion-explorer is the only writer of all four.
--
-- exploration_work: one row per request, a refused one too, with its reason. Each step is added as it finishes, so a restart
--   or presence OFF loses nothing. mode is hidden from Orion only while the comparison of modes runs: never grant this table
--   to orion_readonly, who reads orion_scope.exploration_work (scripts/sql/2026-12-16_grant_orion_readonly_exploration.sql).
-- work_chain: what grew from one start. It is not a thought_episode.
-- exploration_finding: written once, never edited. New evidence makes a new row that names the one it replaces.
-- link_candidate: never read by the working context.
--
-- Apply BEFORE deploying orion-explorer, and then its role (scripts/sql/2026-12-16_create_role_orion_explorer.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_exploration_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS work_chain (
    chain_id text PRIMARY KEY,
    root_ref text NOT NULL,
    root_kind text NOT NULL CHECK (root_kind IN ('thing', 'scout_look', 'prime_request', 'link_candidate')),
    started_by_prime boolean NOT NULL,
    limits_json jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('open', 'closed')),
    thought_episode_id text,
    opened_at timestamptz NOT NULL,
    closed_at timestamptz
);
CREATE INDEX IF NOT EXISTS idx_work_chain_root ON work_chain (root_ref, opened_at);

CREATE TABLE IF NOT EXISTS exploration_work (
    work_id text PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('explorer', 'investigator')),
    chain_id text NOT NULL REFERENCES work_chain (chain_id),
    parent_id text,
    domain text NOT NULL CHECK (domain IN ('memory', 'graph', 'body', 'organ', 'intention')),
    start_ref text NOT NULL,
    mode text NOT NULL CHECK (mode IN ('context_led', 'coverage', 'wandering', 'due', 'request', 'check')),
    depth integer NOT NULL,
    why text NOT NULL,
    asked_by text,
    limits_json jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('requested', 'admitted', 'refused', 'running', 'done', 'failed', 'stopped')),
    reason text,
    waiting_on text,
    waited_seconds double precision NOT NULL,
    db_seconds double precision NOT NULL,
    pick_seconds double precision NOT NULL,
    wall_seconds double precision NOT NULL,
    steps_json jsonb NOT NULL,
    opened_refs text[] NOT NULL,
    result_json jsonb,
    requested_at timestamptz NOT NULL,
    admitted_at timestamptz,
    started_at timestamptz,
    finished_at timestamptz,
    CHECK (reason IS NOT NULL OR state NOT IN ('refused', 'failed', 'stopped'))
);
CREATE INDEX IF NOT EXISTS idx_exploration_work_chain ON exploration_work (chain_id);
CREATE INDEX IF NOT EXISTS idx_exploration_work_state ON exploration_work (state, requested_at);
CREATE INDEX IF NOT EXISTS idx_exploration_work_start ON exploration_work (start_ref, requested_at);
CREATE INDEX IF NOT EXISTS idx_exploration_work_time ON exploration_work (requested_at);
CREATE INDEX IF NOT EXISTS idx_exploration_work_opened ON exploration_work USING gin (opened_refs);

CREATE TABLE IF NOT EXISTS exploration_finding (
    finding_id text PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('deviation', 'connection', 'bridge', 'convergence', 'contradiction', 'gap')),
    things text[] NOT NULL,
    evidence_refs text[] NOT NULL CHECK (cardinality(evidence_refs) > 0),
    measure double precision NOT NULL,
    measure_json jsonb NOT NULL,
    work_id text,
    look_id text,
    chain_id text NOT NULL REFERENCES work_chain (chain_id),
    upstream text NOT NULL,
    shares_with text[] NOT NULL,
    replaces text,
    found_at timestamptz NOT NULL,
    CHECK (work_id IS NOT NULL OR look_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS idx_exploration_finding_time ON exploration_finding (found_at);
CREATE INDEX IF NOT EXISTS idx_exploration_finding_things ON exploration_finding USING gin (things);

CREATE TABLE IF NOT EXISTS link_candidate (
    candidate_id text PRIMARY KEY,
    a_ref text NOT NULL,
    b_ref text NOT NULL,
    proposed_by text NOT NULL CHECK (proposed_by IN ('name', 'vector')),
    proposed_from text NOT NULL,
    proposed_at timestamptz NOT NULL,
    state text NOT NULL CHECK (state IN ('open', 'confirmed', 'rejected')),
    work_id text,
    opened_refs text[] NOT NULL,
    evidence_refs text[] NOT NULL,
    checked_at timestamptz,
    UNIQUE (a_ref, b_ref),
    CHECK (state <> 'confirmed' OR cardinality(evidence_refs) > 0)
);
CREATE INDEX IF NOT EXISTS idx_link_candidate_state ON link_candidate (state, proposed_at);
