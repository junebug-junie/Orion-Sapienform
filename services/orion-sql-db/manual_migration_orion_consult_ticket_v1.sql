-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Juniper's answer on a consult brief files a GitHub issue (2026-12-17).
--
-- orion_consult gains:
--   discussion_at / discussion_note: she pressed "Needs discussion" (her note is optional). The brief
--     stays open: she can still say yes or no.
--   ticket_state: NULL (no ticket was ever asked for: every answer from before this migration) |
--     waiting | filing | filed | nothing_to_file | failed.
--   ticket_url: the one issue of this consult. ticket_error: why the last try failed, in plain words.
--   ticket_attempts / ticket_tried_at: tries so far, and the current claim.
--
-- Additive only. Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_orion_consult_ticket_v1.sql
-- Rollback (additive): ALTER TABLE orion_consult DROP COLUMN discussion_at, DROP COLUMN discussion_note, DROP COLUMN ticket_state, DROP COLUMN ticket_url, DROP COLUMN ticket_error, DROP COLUMN ticket_attempts, DROP COLUMN ticket_tried_at;

ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS discussion_at TIMESTAMPTZ;
ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS discussion_note TEXT;
ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS ticket_state TEXT;
ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS ticket_url TEXT;
ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS ticket_error TEXT;
ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS ticket_attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE orion_consult ADD COLUMN IF NOT EXISTS ticket_tried_at TIMESTAMPTZ;
