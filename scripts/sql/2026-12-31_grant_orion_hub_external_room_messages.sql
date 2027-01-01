-- Let Hub read the stored messages of outside rooms, for GET /api/external-rooms/messages (the CallSyne bridge rebuilds its ledger
-- from it after a restart). And let orion-durable-runs read them: the day dream says when a reply never reached its room. Read only. Not a migration. Idempotent. The table exists (orion-sql-writer makes it at start).
-- Needed before orion-hub and orion-durable-runs restart. The pull does it: scripts/rebuild_services_from_git_diff.sh runs scripts/apply_service_grants.py,
-- which grants what config/integration/postgres_table_writers.yaml lists. This file is the same right by hand.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.external_room_messages TO orion_hub, orion_durable_runs;
COMMIT;
