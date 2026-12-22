-- orion-cortex-exec's login (orion_cortex_exec) gets SELECT on the 6
-- felt_state_reader projection/summary tables that were missing from the
-- original swing-3 role grant (issue #5539).
-- The same grants are in scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql;
-- this file is the small incremental grant to apply to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Do not re-run the full role file with a password. That resets the password (issue #5055).
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.substrate_active_node_pressure_projection TO orion_cortex_exec;
GRANT SELECT ON public.substrate_attention_broadcast_projection TO orion_cortex_exec;
GRANT SELECT ON public.substrate_endogenous_curiosity_candidates TO orion_cortex_exec;
GRANT SELECT ON public.substrate_episode_summaries TO orion_cortex_exec;
GRANT SELECT ON public.substrate_execution_trajectory_projection TO orion_cortex_exec;
GRANT SELECT ON public.substrate_transport_bus_projection TO orion_cortex_exec;
COMMIT;
-- Undo: REVOKE SELECT ON public.substrate_active_node_pressure_projection, public.substrate_attention_broadcast_projection, public.substrate_endogenous_curiosity_candidates, public.substrate_episode_summaries, public.substrate_execution_trajectory_projection, public.substrate_transport_bus_projection FROM orion_cortex_exec;
