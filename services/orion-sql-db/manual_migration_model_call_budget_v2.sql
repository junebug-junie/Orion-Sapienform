-- ORION-MIGRATION-REQUIRED-BY: none Step 7b extends the shared model-call counter with effective share tracking, sweeper indexes, and counted-not-carded refusals before callers reserve (issue #5571, issue #5570)
-- Shared model-call budget counter v2 additions (issue #5570, issue #5571, Step 7b).
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections "Model calls" and "Missing questions".
-- Code: orion/exploration/call_budget.py.
--
-- What this adds on top of manual_migration_model_call_budget_v1.sql:
--   1. model_call_budget_event.exploration_share_at_reserve (nullable integer):
--      stamped on each reserved row from the caller's active MODEL_CALL_EXPLORATION_SHARE so
--      orion_scope.model_call_budget_status can expose exploration_share_effective (NULL until a caller runs).
--   2. Partial concurrent indexes on model_call_budget_event for the orphaned-reservation sweeper
--      and latest-effective-share lookup.
--      One more lifecycle step than v1 lists: refunded/orphaned -> consumed, when a swept caller was only
--      slow and its call did reach a model. That row keeps refunded_at (the sweep time) and
--      refund_reason = 'orphaned', so a swept-then-counted call stays visible.
--   3. model_call_budget_refusal (append-only):
--      records counted-not-carded budget refusals across reserve_call, reserve_planned_calls, and
--      claim_hourly_slot so Orion can tell "gate consulted and refused" from "gate never consulted"
--      directly from orion_scope.model_call_budget_status without polluting active call counts.
--      reason is a closed list, the same one as REFUSAL_REASONS in orion/exploration/call_budget.py. Read it with:
--        SELECT pg_get_constraintdef(oid) FROM pg_constraint
--         WHERE conrelid = to_regclass('public.model_call_budget_refusal') AND contype = 'c';
--
-- Never grant public.model_call_budget_refusal directly to orion_readonly; Orion reads aggregates
-- through scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql (orion_scope views).
--
-- Apply AFTER services/orion-sql-db/manual_migration_model_call_budget_v1.sql and BEFORE Step 7b
-- callers reserve calls:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_model_call_budget_v2.sql
-- Additive and idempotent. Uses CONCURRENTLY for indexes on existing table model_call_budget_event
-- (do not wrap in BEGIN/COMMIT).
-- An interrupted CONCURRENTLY build leaves an INVALID index that IF NOT EXISTS then skips. The drift gate
-- (orion/sql_migration_drift.py) reports it. Check:
--   SELECT c.relname, i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
--    WHERE c.relname IN ('idx_model_call_budget_event_reserved', 'idx_model_call_budget_event_share_observed');
-- If one is false: DROP INDEX CONCURRENTLY <name>; then run this file again.

ALTER TABLE model_call_budget_event
    ADD COLUMN IF NOT EXISTS exploration_share_at_reserve integer;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_model_call_budget_event_reserved
    ON model_call_budget_event (reserved_at ASC)
    WHERE status = 'reserved';

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_model_call_budget_event_share_observed
    ON model_call_budget_event (reserved_at DESC)
    WHERE exploration_share_at_reserve IS NOT NULL;

CREATE TABLE IF NOT EXISTS model_call_budget_refusal (
    refusal_id text PRIMARY KEY,
    refused_at timestamptz NOT NULL,
    op text NOT NULL CHECK (op IN ('reserve_call', 'reserve_planned_calls', 'claim_hourly_slot')),
    use_kind text CHECK (use_kind IS NULL OR use_kind IN ('replicant', 'explorer', 'investigation')),
    band smallint CHECK (band IS NULL OR band BETWEEN 0 AND 5),
    band_group text CHECK (band_group IS NULL OR band_group IN ('bands_0_1', 'band_2', 'band_3', 'bands_4_5')),
    requested_count integer NOT NULL DEFAULT 1 CHECK (requested_count > 0),
    reason text NOT NULL CHECK (reason IN (
        'exploration_share_zero', 'exploration_share_exhausted', 'band_limit_exhausted', 'daily_total_exhausted',
        'daytime_hourly_exhausted', 'call_not_found', 'call_not_reserved', 'call_swept'
    )),
    exploration_share_at_refusal integer NOT NULL CHECK (exploration_share_at_refusal BETWEEN 0 AND 120),
    caller_ref text,
    call_id text
);

CREATE INDEX IF NOT EXISTS idx_model_call_budget_refusal_refused_at
    ON model_call_budget_refusal (refused_at DESC);
