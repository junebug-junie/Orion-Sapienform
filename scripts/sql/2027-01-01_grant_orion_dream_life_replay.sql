-- Night ideation Patch 1: orion-dream reads lived-day replay sources.
-- SELECT only, to orion_dream. Not to orion_readonly. Blind dream tables stay closed.
-- Apply after merge, or by hand:
--   docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2027-01-01_grant_orion_dream_life_replay.sql
-- The pull also gives missing SELECT rights to a service login that exists
-- (scripts/apply_service_grants.py), from config/integration/postgres_table_writers.yaml.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.orion_want_event TO orion_dream;
GRANT SELECT ON public.orion_project TO orion_dream;
GRANT SELECT ON public.orion_project_step TO orion_dream;
GRANT SELECT ON public.reverie_visual_chain TO orion_dream;
GRANT SELECT ON public.reverie_question TO orion_dream;
GRANT SELECT ON public.retro_play_sessions TO orion_dream;
COMMIT;
-- Undo: REVOKE SELECT ON public.orion_want_event, public.orion_project, public.orion_project_step, public.reverie_visual_chain, public.reverie_question, public.retro_play_sessions FROM orion_dream;
