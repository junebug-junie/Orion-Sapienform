-- Orion reads when a spoken message was heard, whether the chime played, and what became of it (question 1 on PR #6001).
-- status 'no_report' with its reason is in it: nobody knows whether that chime played.
-- Times, surface and codes only: the table holds none of Juniper's words. Every column is named. Nothing here is randomized.
-- WAITS FOR JUNIPER'S YES (the standing yes covers it).
-- Apply after services/orion-sql-db/manual_migration_hub_spoken_continuer_v1.sql and after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-27_grant_orion_readonly_hub_spoken_continuer.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (continuer_id, kind, correlation_id, session_id, surface, speech_ended_at, speech_end_from, heard_at, sent_at, played_at, status, reason, sound_key, audio_ms, created_at) ON public.hub_spoken_continuer TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.hub_spoken_continuer FROM orion_readonly;
