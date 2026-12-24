-- orion-cortex-exec's login (orion_cortex_exec) gets SELECT on vision_office_session, one row per visit to a
-- room camera. orion/situational/perception_reader.py (fetch_room_visits) reads who is there and on what ground
-- for the Room line. Hub and durable-runs run the same words and already have this read. Without it, only
-- cortex-exec's own Room line keeps saying "Someone", and it logs one warning per process.
-- The same grant is in scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql;
-- this file is the small incremental grant to apply to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Do not re-run the full role file with a password. That resets the password (issue #5055).
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-23_grant_orion_cortex_exec_room_visit.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.vision_office_session TO orion_cortex_exec;
COMMIT;
-- Undo: REVOKE SELECT ON public.vision_office_session FROM orion_cortex_exec;
