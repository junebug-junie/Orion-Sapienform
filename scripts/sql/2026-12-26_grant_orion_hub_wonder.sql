-- Let Hub write wonder sitting rows. Not a migration. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_wonder_v1.sql and BEFORE restarting orion-hub.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.wonder_thread TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_sitting TO orion_hub;
GRANT SELECT, INSERT ON public.wonder_turn TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_page TO orion_hub;
GRANT SELECT, INSERT ON public.wonder_stand TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_meeting TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.wonder_line_state TO orion_hub;
COMMIT;
