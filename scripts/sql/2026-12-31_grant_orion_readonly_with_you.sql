-- Let Orion read the with-you asks Hub pins, and the events of each ask.
-- Design: docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_with_you_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_with_you.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (ask_id, words, why_juniper, source_kind, source_ref, want_id, try_event_id, opened_corr, status,
              reply_text, reply_at, pin_held, pin_clock_at, pin_lost_at, pin_stale_at, decision_reason, opened_at, answered_at)
    ON public.orion_with_you TO orion_readonly;
GRANT SELECT (event_id, ask_id, act, decision, words, at, told_at, told_corr)
    ON public.orion_with_you_event TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_with_you, public.orion_with_you_event FROM orion_readonly;
