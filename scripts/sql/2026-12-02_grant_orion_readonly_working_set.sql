-- Write down the tables Orion's read-only role already reads but no grant file named (issue #4280).
--
-- WHY. Until 2026-12-02 a default privilege (pg_default_acl, postgres in schema public -> orion_readonly) granted
-- every new public table to orion_readonly. 2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql removed it, but
-- removing a default does not take back grants it already made. These tables were readable live on 2026-12-02
-- (has_table_privilege = t) and named by no file in scripts/sql or services/*/*.sql. Some are load-bearing for
-- Orion's curiosity runner, replay sandbox and dig kit (journal_entries, chat_history_log, vision_events).
-- cockpit_turn_sighting left this list on 2026-12-11: raw held a structural arm key. The stripped view is
-- scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql. Putting the table grant back here reopens that key.
-- Without a file, the next migration that re-creates one of them would cut Orion off silently.
-- Juniper, 2026-12-02: Orion gets the source rows ("i dont see why we wouldnt give orion access").
--
-- Each was checked for an experiment arm: none has an arm column, and the live gate's content sweep found no arm
-- key in their JSON (scripts/check_orion_readonly_blind_live.py). That gate now fails on any readable table that no
-- grant file names, so this list cannot drift again unnoticed.
--
-- Live today this changes nothing (every grant below already exists). Not a migration; idempotent; safe to re-run.
--
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-02_grant_orion_readonly_working_set.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT ON public.chat_history_log TO orion_readonly;
GRANT SELECT ON public.cognition_traces TO orion_readonly;
GRANT SELECT ON public.episode_memory_referent TO orion_readonly;
GRANT SELECT ON public.field_goal_episode TO orion_readonly;
GRANT SELECT ON public.field_goal_episode_artifact TO orion_readonly;
GRANT SELECT ON public.grammar_events TO orion_readonly;
GRANT SELECT ON public.heartbeat_seat_rollup_5m TO orion_readonly;
GRANT SELECT ON public.journal_entries TO orion_readonly;
GRANT SELECT ON public.recall_telemetry TO orion_readonly;
GRANT SELECT ON public.substrate_durable_run_state TO orion_readonly;
GRANT SELECT ON public.substrate_node_pe_history_snapshot_20261124 TO orion_readonly;
GRANT SELECT ON public.substrate_reduction_cursor TO orion_readonly;
GRANT SELECT ON public.vision_events TO orion_readonly;
GRANT SELECT ON public.vision_motion_story_part_verdict TO orion_readonly;
GRANT SELECT ON public.vision_motion_story_parts TO orion_readonly;
GRANT SELECT ON public.vision_motion_story_verdict_source TO orion_readonly;

COMMIT;

-- Verify: python3 scripts/check_orion_readonly_blind_live.py   (exit 0)
