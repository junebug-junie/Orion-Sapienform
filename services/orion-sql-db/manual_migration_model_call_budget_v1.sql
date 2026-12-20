-- ORION-MIGRATION-REQUIRED-BY: none Step 7a ships the shared model-call counter table and library; callers wire it in Step 7b (issue #5159)
-- Shared model-call budget counter for replicant, explorer, and investigation calls (issue #5159, Step 7a).
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections "Model calls" and "Missing questions".
-- Code: orion/exploration/call_budget.py.
--
-- One row per reserved model call (not per GPU hold: ten calls inside one GPU hold create ten rows).
-- Status lifecycle:
--   reserved -> consumed  (the call reached a model; counts even if the model call failed)
--   reserved -> refunded  (the call never reached a model; stops counting against 24h, share, band, and hourly limits)
-- Prime, curiosity runs, today's curiosity replica, and Juniper's chat turns are NOT stored in this table.
--
-- Never grant public.model_call_budget_event directly to orion_readonly; Orion reads through
-- scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql (orion_scope views).
--
-- Apply BEFORE Step 7b callers start reserving calls:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_model_call_budget_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS model_call_budget_event (
    call_id text PRIMARY KEY,
    use_kind text NOT NULL CHECK (use_kind IN ('replicant', 'explorer', 'investigation')),
    band smallint NOT NULL CHECK (band BETWEEN 0 AND 5),
    band_group text NOT NULL CHECK (band_group IN ('bands_0_1', 'band_2', 'band_3', 'bands_4_5')),
    status text NOT NULL CHECK (status IN ('reserved', 'consumed', 'refunded')),
    reserved_at timestamptz NOT NULL,
    hourly_claimed_at timestamptz,
    consumed_at timestamptz,
    refunded_at timestamptz,
    refund_reason text,
    caller_ref text,
    gpu_lease_id text,
    plan_batch_id text,
    CHECK (status <> 'consumed' OR consumed_at IS NOT NULL),
    CHECK (status <> 'refunded' OR refunded_at IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_model_call_budget_event_active_day
    ON model_call_budget_event (reserved_at DESC)
    WHERE status <> 'refunded';

CREATE INDEX IF NOT EXISTS idx_model_call_budget_event_active_hour
    ON model_call_budget_event (hourly_claimed_at DESC)
    WHERE status <> 'refunded' AND hourly_claimed_at IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_model_call_budget_event_plan_batch
    ON model_call_budget_event (plan_batch_id)
    WHERE plan_batch_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_model_call_budget_event_gpu_lease
    ON model_call_budget_event (gpu_lease_id)
    WHERE gpu_lease_id IS NOT NULL;
