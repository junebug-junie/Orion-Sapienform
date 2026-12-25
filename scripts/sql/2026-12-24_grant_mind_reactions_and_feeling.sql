-- Read rights for three switches that ship off (mind design steps 5 and 6, issue #5159):
--   orion_substrate_runtime: ATTENTION_REACTIONS_ENABLED, AROUSAL_SPELL_ATTENTION_ENABLED
--   orion_thought:           ORION_REVERIE_AGENDA_THREADS_ENABLED
-- The same lines are in the two role files of 2026-12-11, which also reset the passwords; this is the small one to apply to
-- roles that already exist. Not a migration. SELECT only. Idempotent. Waits for Juniper's yes.
-- Nothing needs it while the switches are off. Apply it BEFORE a switch is turned on. Without it the read fails, the log says
-- so (substrate_reactions_read_failed, substrate_arousal_spells_read_failed, reverie_seed_read_failed), and nothing changes.
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-24_grant_mind_reactions_and_feeling.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.experience_use TO orion_substrate_runtime;
GRANT SELECT ON public.substrate_attention_schema TO orion_substrate_runtime;
GRANT USAGE ON SCHEMA orion_scope TO orion_substrate_runtime, orion_thought;
-- The view, not the table: it leaves out the arm of a blind experiment, and these words can reach Orion.
GRANT SELECT ON orion_scope.temporal_self_event TO orion_substrate_runtime, orion_thought;
COMMIT;
-- Undo: REVOKE SELECT ON public.experience_use, public.substrate_attention_schema FROM orion_substrate_runtime;
--       REVOKE SELECT ON orion_scope.temporal_self_event FROM orion_substrate_runtime, orion_thought;
