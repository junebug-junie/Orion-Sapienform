-- Let Orion read public.orion_project_session (spec 2026-12-16 section 5, part 3).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER manual_migration_orion_project_v7.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-20_grant_orion_readonly_project_session.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.orion_project_session FROM orion_readonly;
GRANT SELECT (
    session_id, project_id, concern_id, correlation_id, state,
    asked_at, woke_at, woke_source, ready_at, end_by, closing_at, shutdown_at, ended_at,
    woken_by, steps_run, active_run_id, active_lease_ids, leases_seen, heat_verdict,
    heat_stale_since, peak_cabinet_temp_c, closet_temp_start_c, closet_temp_peak_c,
    end_reason, notified_juniper_at, updated_at
) ON public.orion_project_session TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.orion_project_session FROM orion_readonly;
