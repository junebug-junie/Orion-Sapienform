-- What the two services need so Orion can carry an attention win (design
-- docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md).
-- 1. attention_win_offered: the wins that were offered to Orion, and nothing about the winner test. Hub reads it. It is a
--    view because attention_win_offer also says which wins were held back, and Orion's turns run in Hub.
--    BLIND: never grant this view or its table to orion_readonly. It is in public, not in orion_scope, for that reason.
-- 2. orion_letter_input: Hub stores a reply, orion-durable-runs reads it and marks which letter used it.
-- The same grants are in the two role files (2026-12-11_create_role_orion_hub.sql, ..._orion_durable_runs.sql). Do not
-- re-run those: they reset the password (issue #5055).
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES. Apply AFTER
-- services/orion-sql-db/manual_migration_attention_win_offer_v1.sql and manual_migration_orion_letter_input_v1.sql,
-- and BEFORE deploying orion-hub:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-22_grant_services_attention_win_carry.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE OR REPLACE VIEW public.attention_win_offered WITH (security_barrier = true) AS
  SELECT o.win_id, o.source, o.won_at, o.what_happened, o.evidence_ref, o.salience
    FROM public.attention_win_offer o
   WHERE o.arm = 'offered' OR o.proof;
REVOKE ALL ON public.attention_win_offered FROM PUBLIC;
REVOKE ALL ON public.attention_win_offered FROM orion_readonly;
GRANT SELECT ON public.attention_win_offered TO orion_hub;
GRANT SELECT, INSERT ON public.orion_letter_input TO orion_hub;
GRANT SELECT ON public.orion_letter_input TO orion_durable_runs;
REVOKE UPDATE ON public.orion_letter_input FROM orion_durable_runs;
GRANT UPDATE ("used_by_letter_date") ON public.orion_letter_input TO orion_durable_runs;
COMMIT;
-- Undo: DROP VIEW public.attention_win_offered; REVOKE ALL ON public.orion_letter_input FROM orion_hub, orion_durable_runs;
