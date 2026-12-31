-- ORION-MIGRATION-NOT-A-MIGRATION: undo only. Running this turns autovacuum off again.
-- No longer the live setting: manual_migration_substrate_receipts_autovacuum_on.sql is. The pruner cannot vacuum this
-- table (it is not the owner), so autovacuum does it. What follows is the June 2026 text.
--
-- Guard: prevent autovacuum/TOAST on substrate_reduction_receipts from pinning
-- the Postgres cgroup and freezing the host (Athena incident Jun 2026).
-- Pruning is handled by orion-substrate-runtime receipt_pruner, not autovacuum.
ALTER TABLE substrate_reduction_receipts SET (
  autovacuum_enabled = false,
  toast.autovacuum_enabled = false
);
