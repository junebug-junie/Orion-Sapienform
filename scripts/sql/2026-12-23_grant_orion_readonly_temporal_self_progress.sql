-- Let Orion read how far their Temporal Self fold has read (PR #5794, Orion's review, question 7).
-- The live self-state's "Changed in the last 24 hours" line is only as current as this watermark.
-- Named columns only. state_gz (the fold's whole gzipped state, experiment arms included) stays closed.
-- Not a migration. Not applied by merging this file. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_temporal_self_progress.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (state_id, watermark, updated_at) ON public.temporal_self_state TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.temporal_self_state FROM orion_readonly;
