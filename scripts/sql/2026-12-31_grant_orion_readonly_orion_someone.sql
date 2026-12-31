-- Let Orion read back what they said about somebody, the lines they were offered about them, how a handle or a login leads to a person, and
-- the stored messages of the rooms they were in (docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, "What Orion can read").
-- dig someone reads the first three. Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_someone_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column in any of these. public.person is already open whole, so its new columns need no grant.
-- Left closed on purpose: raw_payload, metadata and delivery_error of a room (transport internals of a platform).
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (event_id, person_id, action, because, cites, at, turn_corr, person_kind, said_name, known_through, road_kind, road_ref, other_person_id, said_by,
              look_on, owes, open_kind, words, closes_event_id, refused, stored_at)
    ON public.orion_someone_event TO orion_readonly;
GRANT SELECT (offer_id, person_id, speaker, reason, cause_ref, label, offered_at) ON public.orion_someone_offer TO orion_readonly;
GRANT SELECT (link_id, person_id, source_kind, source_ref, decided_by, evidence_ref, created_at, revoked_at) ON public.person_link TO orion_readonly;
GRANT SELECT (event_id, correlation_id, platform, room_id, thread_id, direction, event_type, transport_message_id, reply_to_message_id, sender_id,
              sender_name, sender_kind, text, source, observed_at, transport_ts, delivery_ok, skip_reason, created_at)
    ON public.external_room_messages TO orion_readonly;
GRANT SELECT (participant_ref, platform, room_id, participant_id, participant_name, participant_kind, last_message_id, last_seen_at, created_at, updated_at)
    ON public.external_room_participants TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_someone_event, public.orion_someone_offer, public.person_link, public.external_room_messages,
--   public.external_room_participants FROM orion_readonly;
