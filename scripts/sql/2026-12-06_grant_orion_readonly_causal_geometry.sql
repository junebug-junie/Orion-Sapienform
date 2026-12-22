-- orion_readonly SELECT so Orion can audit Causal Geometry V2 before the first
-- live row exists (PR #4518 / issue #3291).
--
-- causal_geometry_snapshots: the output table Hub already reads as a service role.
-- bus_traffic_rollup_5m: every `bus:` channel in the live loader.
-- chat_message: only timestamp + role -- the loader counts user messages
-- (`world:juniper_messages`) and never reads body. Full-table SELECT would
-- expose Juniper's chat to the FCC sandbox; column grant matches the SQL.
--
-- Not auto-applied. Operator, from the host:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-06_grant_orion_readonly_causal_geometry.sql

BEGIN;

GRANT SELECT ON public.causal_geometry_snapshots TO orion_readonly;
GRANT SELECT ON public.bus_traffic_rollup_5m TO orion_readonly;
GRANT SELECT (timestamp, role) ON public.chat_message TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.causal_geometry_snapshots FROM orion_readonly;
--   REVOKE SELECT ON public.bus_traffic_rollup_5m FROM orion_readonly;
--   REVOKE SELECT (timestamp, role) ON public.chat_message FROM orion_readonly;
--
-- Verify:
--   SELECT has_table_privilege('orion_readonly', 'public.causal_geometry_snapshots', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.bus_traffic_rollup_5m', 'SELECT'),
--          has_column_privilege('orion_readonly', 'public.chat_message', 'timestamp', 'SELECT'),
--          has_column_privilege('orion_readonly', 'public.chat_message', 'role', 'SELECT');
--   -- expect: t, t, t, t
--   SELECT has_table_privilege('orion_readonly', 'public.chat_message', 'SELECT');
--   -- expect: f (column grant does not set table privilege)
