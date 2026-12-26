-- What Orion used from their memory, and what they hold (living memory, build 1). dig fading / dig hold read these.
-- memory_use_reading   one row per chat reply read: what it was offered, what it used, and how often the reader was wrong (decoys)
-- memory_mark          the memories used, with the reply's own words
-- memory_hold_event    what Orion holds or let go, in their words
-- No experiment arm is in here: the decoys check the reader, not Orion. Every column of the three tables is named.
-- Apply after services/orion-sql-db/manual_migration_living_memory_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (reading_id, organ, correlation_id, output_ref, list_refs, output_at, read_at, status, offered, without_text, decoys, decoys_claimed, marks, quote_not_in_reply, unknown_label, list_degraded, model_id, prompt_version, stored_at) ON public.memory_use_reading TO orion_readonly;
GRANT SELECT (reading_id, memory_ref, organ, output_ref, output_at, quote) ON public.memory_mark TO orion_readonly;
GRANT SELECT (event_id, memory_ref, action, because, at, turn_corr, stored_at) ON public.memory_hold_event TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.memory_use_reading, public.memory_mark, public.memory_hold_event FROM orion_readonly;
