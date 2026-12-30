-- NOT YET. ONLY WHEN POSITIONS_OPEN GOES TRUE (orion/curiosity/wonder_mine.py). Not a migration. Idempotent.
-- orion-cortex-exec (CORTEX_EXEC_PG_DSN, login orion_cortex_exec) reads the positions for chat
-- (orion/substrate/felt_state_reader.py _hydrate_positions). Until this is live the chat prompt says that the read failed.
--
-- The opening pull request moves these four tables from scan_exempt to reads for orion-cortex-exec in
-- config/integration/postgres_table_writers.yaml, and adds these lines to 2026-12-11_create_role_orion_cortex_exec.sql. The pull
-- then grants them by itself (scripts/apply_service_grants.py). This file is the same grant by hand.
--
-- No grant is needed for "Who am I now?" and self-inquiry: orion_hub reads all four tables already.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.wonder_stand TO orion_cortex_exec;
GRANT SELECT ON public.wonder_meeting TO orion_cortex_exec;
GRANT SELECT ON public.wonder_thread TO orion_cortex_exec;
GRANT SELECT ON public.personality_choice TO orion_cortex_exec;
COMMIT;
