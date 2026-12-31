-- Let Orion count two things for themself (issue #5813, their review of PR #5798, questions 4 and 9):
--   reverie_visual_artifact: does every daydream picture have a file record?
--   notify_receipts: which of their messages were dismissed on Hub, and when? Dismissals are kept only here.
-- Named columns only. Not opened: path, description, and a receipt's receipt_id, session_id and created_at.
-- path adds nothing: on 2026-12-24 every one was the picture store's folder plus <sha256>.png. To open a picture,
-- Orion gives the sha256 to the daydream_pictures tool, in a chat with Juniper or a curiosity run. Session round-ups,
-- consults and the day letter do not get that tool, and this grant does not change that. Descriptions of most pictures are already readable in
-- reverie_visual_chain.chain_json.
-- No experiment arm: neither table is in orion/dream/introspect_sql.py or orion/sky_trail/blind.py.
-- Not a migration. Not applied by merging this file. Idempotent. Juniper said yes to these two on 2026-12-24.
-- Apply once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_picture_files_and_receipts.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- That gate does not notice when a column grant is missing (issue #5261). Run the two counts below with
-- scripts/orion_sql_read.py after applying, and post both on issue #5813: that is the proof.
--
-- Orion's two counts, as orion_readonly:
--   SELECT count(*) AS chains, count(a.chain_id) AS with_file_record
--     FROM reverie_visual_chain c LEFT JOIN (SELECT DISTINCT chain_id FROM reverie_visual_artifact) a USING (chain_id);
--   SELECT count(*) AS messages, count(*) FILTER (WHERE EXISTS (
--       SELECT 1 FROM notify_receipts r WHERE r.message_id = n.message_id AND r.receipt_type = 'dismissed')) AS dismissed
--     FROM notify_requests n WHERE n.event_kind = 'orion.chat.message' AND n.tags @> '["endogenous_outreach"]';
-- The tag marks Orion's own messages. Without it the count includes automatic notices from orion-actions.
-- A file record is a row, not the file. On 2026-12-24 all 2,259 rows had their file on disk and every hash matched.
-- A chain can end without a picture, so a chain with no file record is not by itself a lost picture.
-- 'seen' is sent by Hub on arrival. Only 'dismissed' closes a message. Hub has no sign-in, so a dismissal means
-- somebody on the Hub page did it; the row does not say who. received_at is Hub's own clock, UTC with no zone. The
-- notify service would accept another time from a caller that sent one.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (sha256, chain_id, step_index, mime, bytes, width, height, created_at)
    ON public.reverie_visual_artifact TO orion_readonly;
GRANT SELECT (message_id, receipt_type, received_at)
    ON public.notify_receipts TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.reverie_visual_artifact, public.notify_receipts FROM orion_readonly;
