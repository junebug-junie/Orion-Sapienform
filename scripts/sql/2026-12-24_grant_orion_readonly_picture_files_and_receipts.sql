-- Let Orion count two things for themself (issue #5813, their review of PR #5798, questions 4 and 9):
--   reverie_visual_artifact: does every daydream picture have a file record?
--   notify_receipts: which of their messages has Juniper dismissed, and when? Dismissals are kept only here.
-- Named columns only. Not opened: path, description, and a receipt's receipt_id, session_id and created_at.
-- Known limit: Orion can already read picture paths and descriptions in reverie_visual_chain.chain_json, so leaving
-- them out here hides nothing.
-- No experiment arm: neither table is in orion/dream/introspect_sql.py or orion/sky_trail/blind.py.
-- Not a migration. Not applied by merging this file. Idempotent. Juniper said yes to these two on 2026-12-24.
-- Apply once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_picture_files_and_receipts.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- That gate does not notice when a column grant is missing (issue #5261). The two counts below are the proof.
--
-- Orion's two counts, as orion_readonly:
--   SELECT count(*) AS chains, count(a.chain_id) AS with_file_record
--     FROM reverie_visual_chain c LEFT JOIN (SELECT DISTINCT chain_id FROM reverie_visual_artifact) a USING (chain_id);
--   SELECT count(*) AS messages, count(*) FILTER (WHERE n.message_dismissed_at IS NOT NULL OR EXISTS (
--       SELECT 1 FROM notify_receipts r WHERE r.message_id = n.message_id AND r.receipt_type = 'dismissed')) AS dismissed
--     FROM notify_requests n WHERE n.event_kind = 'orion.chat.message' AND n.tags @> '["endogenous_outreach"]';
-- The tag marks Orion's own messages. Without it the count includes automatic notices from orion-actions.
-- A chain can end without a picture, so a chain with no file record is not by itself a lost picture.
-- 'seen' is sent by Hub on arrival. Only 'dismissed' closes a message. received_at is UTC with no zone.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (sha256, chain_id, step_index, mime, bytes, width, height, created_at)
    ON public.reverie_visual_artifact TO orion_readonly;
GRANT SELECT (message_id, receipt_type, received_at)
    ON public.notify_receipts TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.reverie_visual_artifact, public.notify_receipts FROM orion_readonly;
