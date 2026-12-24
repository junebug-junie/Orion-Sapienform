-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Understanding Step 1a (shadow, issue #5159): Orion's standing picture between chat turns, as versioned, cited claims.
-- Design: docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md. Contracts: orion/schemas/understanding.py.
--
-- Single writer: orion-durable-runs. All five tables are append-only: a grade or a throw-out is a new
-- understanding_version_grade row, never a change to a version or a claim.
-- The current picture is the newest version's claims without those a later understanding_miss names in dropped_claims.
-- understanding_grader_check.wrong_event_id is NULL when no wrong event qualified (judge_verdict no_unrelated_event or
-- no_hard_event); such a row does not count toward n.
--
-- Apply (additive DDL only):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_understanding_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_understanding_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS understanding_version (
    version_id text PRIMARY KEY,
    parent_version_id text,
    created_at timestamptz NOT NULL,
    trigger_kind text NOT NULL,
    trigger_ref text NOT NULL,
    prime_state_ref text,
    model_id text NOT NULL,
    route text NOT NULL,
    elapsed_ms double precision NOT NULL,
    expectation_ids text[] NOT NULL DEFAULT '{}',
    claims_before integer NOT NULL DEFAULT 0,
    dropped_claims jsonb NOT NULL DEFAULT '[]'::jsonb,
    refused_claims_by_reason jsonb NOT NULL DEFAULT '{}'::jsonb,
    refused_carried_by_reason jsonb NOT NULL DEFAULT '{}'::jsonb,
    refused_drops_by_reason jsonb NOT NULL DEFAULT '{}'::jsonb,
    refused_citations_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    concern_restatements integer NOT NULL DEFAULT 0,
    seen_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    read_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    unreadable_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    too_old_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    gathered_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb
);
CREATE TABLE IF NOT EXISTS understanding_claim (
    claim_id text PRIMARY KEY,
    version_id text NOT NULL REFERENCES understanding_version (version_id),
    claim_text text NOT NULL,
    citations_json jsonb NOT NULL,
    concern_id text,
    open_thread_ref text,
    carried_from_claim_id text,
    released_concern_id text,
    concern_text text,
    created_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS understanding_version_grade (
    grade_event_id text PRIMARY KEY,
    version_id text NOT NULL REFERENCES understanding_version (version_id),
    grade_status text NOT NULL,
    producer_model_id text NOT NULL,
    judge_model_id text,
    judge_role text,
    grade_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
    lag_reason text,
    thrown_out boolean NOT NULL DEFAULT false,
    thrown_out_at timestamptz,
    thrown_out_reason text,
    recorded_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS understanding_miss (
    miss_id text PRIMARY KEY,
    created_at timestamptz NOT NULL,
    trigger_kind text NOT NULL,
    trigger_ref text NOT NULL,
    outcome text NOT NULL,
    detail text,
    claims_before integer NOT NULL DEFAULT 0,
    dropped_claims jsonb NOT NULL DEFAULT '[]'::jsonb,
    refused_claims_by_reason jsonb NOT NULL DEFAULT '{}'::jsonb,
    refused_carried_by_reason jsonb NOT NULL DEFAULT '{}'::jsonb,
    refused_drops_by_reason jsonb NOT NULL DEFAULT '{}'::jsonb,
    refused_citations_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    concern_restatements integer NOT NULL DEFAULT 0,
    seen_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    read_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    unreadable_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    too_old_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb,
    gathered_by_kind jsonb NOT NULL DEFAULT '{}'::jsonb
);
CREATE TABLE IF NOT EXISTS understanding_grader_check (
    check_id text PRIMARY KEY,
    version_id text NOT NULL REFERENCES understanding_version (version_id),
    claim_id text NOT NULL,
    wrong_event_id text,
    producer_model_id text NOT NULL,
    judge_model_id text,
    judge_role text,
    judge_verdict text NOT NULL,
    pair_tier text NOT NULL,
    wrong_event_kind text,
    same_kind boolean,
    hours_to_nearest_citation double precision,
    arc_adjacent boolean,
    evidence_sha256 text,
    checked_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_understanding_version_created_at ON understanding_version (created_at);
CREATE INDEX IF NOT EXISTS idx_understanding_claim_version_id ON understanding_claim (version_id);
CREATE INDEX IF NOT EXISTS idx_understanding_version_grade_version_id ON understanding_version_grade (version_id, recorded_at);
CREATE INDEX IF NOT EXISTS idx_understanding_miss_created_at ON understanding_miss (created_at);
CREATE INDEX IF NOT EXISTS idx_understanding_grader_check_checked_at ON understanding_grader_check (checked_at);
COMMIT;
