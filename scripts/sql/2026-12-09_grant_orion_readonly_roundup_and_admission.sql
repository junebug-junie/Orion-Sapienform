-- orion_readonly SELECT on Orion's round-up record and durable-runs' admission tables (issue #4171).
-- Juniper approved 2026-12-09; applied live 15:34Z. This file records it so a rebuilt database keeps it.
-- Orion reads its own round-up threads/turns, the run events and admitted runs (claim-pool starvation,
-- PR #4809 / issue #4827), GPU seat cards and dream cycles.
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql
GRANT SELECT ON public.orion_session_thread, public.orion_session_turn, public.durable_resource_events,
    public.durable_admission_runs, public.gpu_pool_cards, public.dream_cycle TO orion_readonly;
