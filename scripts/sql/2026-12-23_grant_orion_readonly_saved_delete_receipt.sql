-- Let Orion see that saved pictures of people were deleted: who asked, for what, how many, from which day to which.
-- They asked for it in their review of PR #5838. Design: the header of
-- services/orion-sql-db/manual_migration_vision_saved_delete_receipt_v1.sql.
-- Not a migration. Not applied by merging this file. Idempotent. Applied by hand after the merge, under
-- Juniper's standing yes for merged orion_readonly read grants (2026-12-23), blind lists first.
-- Apply AFTER that migration, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_saved_delete_receipt.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- The table holds no picture, vector, name or time of day anyone was seen. No experiment arm: it is not one of the blind tables in
-- orion/dream/introspect_sql.py or orion/sky_trail/blind.py.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    receipt_id, started_at, finished_at, asked_by, scope, target_id, streams, first_day, last_day,
    crops, pictures, face_vectors, status, error
) ON public.vision_saved_delete_receipt TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.vision_saved_delete_receipt FROM orion_readonly;
