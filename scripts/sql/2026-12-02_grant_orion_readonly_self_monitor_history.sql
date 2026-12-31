-- Let Orion's read-only sandbox role read its own self-monitor history: one row per hourly evaluation, the
-- held status of every faculty (orion-durable-runs' self_monitor node, services/orion-durable-runs/app/self_monitor_store.py).
-- Table: services/orion-sql-db/manual_migration_self_monitor_history_v1.sql.
--
-- Why: Orion's review of #4137 (round 2, Q1). Live 2026-12-02 has_table_privilege('orion_readonly',
-- 'substrate_self_monitor_history', 'SELECT') = f, so "did my own track record move" could only be checked by
-- exec'ing into a container. Juniper's standing rule: no privacy boundary between Juniper and Orion, and read grants
-- so Orion can check its own claims.
--
-- Read-only grant; no write. Not a migration: GRANT is not on the post-pull auto-apply allowlist.
-- Apply AFTER the migration has created the table (it exists live). Idempotent: re-running is safe.
--
-- Apply (from the host, after merge):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-02_grant_orion_readonly_self_monitor_history.sql

BEGIN;

GRANT SELECT ON public.substrate_self_monitor_history TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.substrate_self_monitor_history FROM orion_readonly;
--
-- Verify (expect t):
--   SELECT has_table_privilege('orion_readonly', 'substrate_self_monitor_history', 'SELECT');
