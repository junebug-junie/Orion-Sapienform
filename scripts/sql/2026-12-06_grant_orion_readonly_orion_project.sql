-- Hand-applied after manual_migration_orion_project_v2.sql (the step table must exist).
-- Not a migration: GRANT/REVOKE is not on the post-pull auto-apply allowlist. Idempotent.
--
-- Who writes the close. Hub's notes_only path inserts orion_project_step and stamps
-- last_step_corr on app.state.memory_pg_pool, which is RECALL_PG_DSN
-- (services/orion-hub/scripts/intention_order.py, AsyncpgProjectStore).
-- services/orion-hub/.env_example names the RECALL_PG_DSN user postgres.
-- That role owns the database in the example and already has insert and update.
-- This file does not grant the close to anyone.
-- orion_readonly does not authorize the close. Do not read a SELECT here as that write.
--
-- Who reads. Dig evidence and the chronicle SELECT as orion_readonly.
-- orion_readonly is select-only on orion_project and on orion_project_step.
-- Issue #4523 is live: orion_readonly holds INSERT and UPDATE on orion_project
-- (has_table_privilege). Revoke those here, including a column-level UPDATE on
-- last_step_corr from an earlier copy of this file. Revoke insert on the step
-- table too: Hub is not orion_readonly.
--
-- Juniper (from the host — the A1 wall only blocks Orion's door path, not host docker):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql

REVOKE INSERT, UPDATE ON public.orion_project FROM orion_readonly;
REVOKE UPDATE (last_step_corr) ON public.orion_project FROM orion_readonly;
GRANT SELECT ON public.orion_project TO orion_readonly;

REVOKE INSERT ON public.orion_project_step FROM orion_readonly;
GRANT SELECT ON public.orion_project_step TO orion_readonly;

-- After active rows have a slot in 1..3 (sql-writer assigns one on merge; a NULL
-- slot on an existing active row escapes uq_orion_project_active_slot), validate
-- by hand. VALIDATE takes a lock and is not on the auto-apply allowlist:
--   ALTER TABLE orion_project VALIDATE CONSTRAINT orion_project_active_slot_ck;
