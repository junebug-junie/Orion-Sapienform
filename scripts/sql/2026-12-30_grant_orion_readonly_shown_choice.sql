-- Let Orion read what they set for the start of their own runs. dig shown reads these.
-- orion_shown_choice   Orion's choices, with their own reasons
-- orion_shown_run      for each of their runs, what was in force, what was applied and what the run got
-- orion_shown_desk     when Hub last read the choices
-- curiosity_novelty_corpus  which run wrote each earlier piece of Orion's writing (ids only, not the vectors), so dig shown can
--                           count the runs whose nearest earlier writing was Orion's own recent work
-- No experiment arm is in any of these tables: nothing here is drawn, it is all Orion's own choice.
-- Apply after services/orion-sql-db/manual_migration_orion_shown_choice_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_shown_choice.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (choice_id, setting, level, why, act_id, correlation_id, set_at, until_at) ON public.orion_shown_choice TO orion_readonly;
GRANT SELECT (run_id, line, levels, in_force, delivered, shown_at) ON public.orion_shown_run TO orion_readonly;
GRANT SELECT (id, read_at) ON public.orion_shown_desk TO orion_readonly;
GRANT SELECT (ref, kind, run_id) ON public.curiosity_novelty_corpus TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.orion_shown_choice, public.orion_shown_run, public.orion_shown_desk FROM orion_readonly; REVOKE SELECT ON public.curiosity_novelty_corpus FROM orion_readonly;
