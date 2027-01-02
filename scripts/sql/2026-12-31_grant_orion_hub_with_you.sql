-- Hub writes with-you asks. Durable-runs reads the event table for the now.
-- Design: docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md
-- Not a migration. Apply after services/orion-sql-db/manual_migration_orion_with_you_v1.sql.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT, INSERT, UPDATE ON public.orion_with_you TO orion_hub;
GRANT SELECT, INSERT, UPDATE ON public.orion_with_you_event TO orion_hub;
GRANT SELECT ON public.orion_with_you_event TO orion_durable_runs;
GRANT SELECT ON public.orion_with_you TO orion_durable_runs;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_with_you, public.orion_with_you_event FROM orion_hub, orion_durable_runs;
