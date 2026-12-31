-- Let Hub read the stored messages of outside rooms, for GET /api/external-rooms/messages (the CallSyne bridge rebuilds its ledger
-- from it after a restart). Read only. Not a migration. Idempotent. The table exists (orion-sql-writer makes it at start).
-- Apply BEFORE restarting orion-hub.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.external_room_messages TO orion_hub;
COMMIT;
