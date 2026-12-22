-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Shared model-call budget counter v4 (issue #5676): an index for the new "counts today" rule.
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, section "Model calls".
-- Code: orion/exploration/call_budget.py.
--
-- A held (reserved) call counts however old it is: idx_model_call_budget_event_reserved (v2) serves that.
-- A consumed call counts for 24 hours from the later of reserved_at and consumed_at:
-- idx_model_call_budget_event_active_day (v1) serves the first, this index the second.
--
-- Apply AFTER manual_migration_model_call_budget_v3.sql (do not wrap in BEGIN/COMMIT):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_model_call_budget_v4.sql
-- An interrupted build leaves an INVALID index that IF NOT EXISTS then skips. The drift gate reports it.
-- If so: DROP INDEX CONCURRENTLY idx_model_call_budget_event_consumed_at;  then run this file again.
-- Additive and idempotent.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_model_call_budget_event_consumed_at
    ON model_call_budget_event (consumed_at DESC)
    WHERE status = 'consumed';
