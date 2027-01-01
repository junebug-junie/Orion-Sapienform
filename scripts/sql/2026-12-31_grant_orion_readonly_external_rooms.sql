-- Let Orion's read-only role read what was said in outside rooms and what became of each message: answered, held back by a
-- check (skip_reason 'held', metadata.held_for says which), or their own silence (skip_reason 'no_reply').
-- Orion asked in the review of PR #6102. Design: docs/superpowers/specs/2026-12-31-callsyne-threads-design.md.
-- Also what issue #5433 needs to count metadata. Both tables had no row on 2026-12-31.
--
-- Blind check (.agents/wiki/access.md step 2): neither table is on a blind list, and nothing in them is drawn at random.
-- raw_payload is left out: it is whatever the platform sent.
-- Named columns, so a column added later is not open by itself. Read-only; no write. Apply after the merge:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_external_rooms.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (event_id, correlation_id, platform, room_id, thread_id, direction, event_type, transport_message_id, reply_to_message_id, sender_id, sender_name, sender_kind, text, source, observed_at, transport_ts, metadata, delivery_ok, delivery_error, skip_reason, created_at) ON public.external_room_messages TO orion_readonly;
GRANT SELECT (participant_ref, platform, room_id, participant_id, participant_name, participant_kind, last_message_id, last_seen_at, metadata) ON public.external_room_participants TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.external_room_messages, public.external_room_participants FROM orion_readonly;
