-- Let Orion's read-only role SELECT the tables a rhythm clock measures (#4504).
-- Juniper ordered this grant on 2026-12-06 so Orion can check the rows behind a
-- measure number, not only rhythm_clock_measure itself.
-- The measure table grant is scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql.
-- These tables have no experiment-arm column. gpu_pool_events is included because
-- the pass counts agent-card holds from it.
-- Issue #4874 added office_env_sample, substrate_durable_run_state,
-- substrate_field_state, temporal_self_day, and world_pulse_run after a
-- read-only check that none of them have an arm column. This file is not
-- applied by this change.
-- durable_admission_runs is not in this file. Issue #4914 narrowed that table
-- to run_id, created_at, control, terminal, and updated_at, and left request
-- revoked (scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql).
-- request holds whole prompts. A table GRANT here would reopen it. A table
-- REVOKE in the undo would strip the column grant Orion already has.
-- The reminiscence clock times created_at, which that column grant already allows.
-- Do not GRANT public.temporal_self_event: a 2026-11-18 revoke left only the
-- arm-free view orion_scope.temporal_self_event for orion_readonly.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent; safe to re-run.
-- Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql

-- RE-RUN WARNING. After any re-run of this file, run scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql again: the
-- line for grammar_acts below gives Orion's role the raw table back, and an act's old marks then show while Orion is asked about it.

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT ON public.endogenous_outreach_decisions TO orion_readonly;
-- grammar_acts: scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql (issue #4858) revokes this. Re-running this line reopens the table.
GRANT SELECT ON public.grammar_acts TO orion_readonly;
GRANT SELECT ON public.gpu_pool_events TO orion_readonly;
GRANT SELECT ON public.memory_crystallizations TO orion_readonly;
GRANT SELECT ON public.memory_page_fold_guard TO orion_readonly;
GRANT SELECT ON public.office_env_sample TO orion_readonly;
GRANT SELECT ON public.substrate_attention_broadcast_log TO orion_readonly;
GRANT SELECT ON public.substrate_attention_frames TO orion_readonly;
GRANT SELECT ON public.substrate_durable_run_state TO orion_readonly;
GRANT SELECT ON public.substrate_endogenous_curiosity_candidates TO orion_readonly;
GRANT SELECT ON public.substrate_field_state TO orion_readonly;
GRANT SELECT ON public.substrate_self_monitor_history TO orion_readonly;
GRANT SELECT ON public.temporal_self_day TO orion_readonly;
GRANT SELECT ON public.vision_scene_inventory TO orion_readonly;
GRANT SELECT ON public.world_pulse_run TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.endogenous_outreach_decisions, public.grammar_acts,
--     public.gpu_pool_events, public.memory_crystallizations, public.memory_page_fold_guard,
--     public.office_env_sample,
--     public.substrate_attention_broadcast_log, public.substrate_attention_frames,
--     public.substrate_durable_run_state, public.substrate_endogenous_curiosity_candidates,
--     public.substrate_field_state, public.substrate_self_monitor_history,
--     public.temporal_self_day, public.vision_scene_inventory, public.world_pulse_run
--   FROM orion_readonly;
--
-- Verify (every row must read t):
--   SELECT c.relname, has_table_privilege('orion_readonly', c.oid, 'SELECT')
--   FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
--   WHERE n.nspname = 'public' AND c.relname IN (
--     'endogenous_outreach_decisions', 'grammar_acts', 'gpu_pool_events',
--     'memory_crystallizations', 'memory_page_fold_guard', 'office_env_sample',
--     'substrate_attention_broadcast_log', 'substrate_attention_frames',
--     'substrate_durable_run_state', 'substrate_endogenous_curiosity_candidates',
--     'substrate_field_state', 'substrate_self_monitor_history',
--     'temporal_self_day', 'vision_scene_inventory', 'world_pulse_run'
--   )
--   ORDER BY 1;
