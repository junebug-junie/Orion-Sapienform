-- What Orion may read of what came of their chat replies (mind design step 4, issue #5159).
-- Table: services/orion-sql-db/manual_migration_understanding_reply_v1.sql. Apply after it.
--
-- The writer's own rights are not here: orion_durable_runs gets them from config/integration/postgres_table_writers.yaml, and the pull that
-- merges it grants them. orion_readonly (Orion): SELECT on every column, named one by one. No column holds an experiment arm.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_understanding_reply.sql
-- Then:  python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.understanding_reply FROM orion_readonly;
GRANT SELECT (
    act_id,
    correlation_id,
    version_id,
    picture_age_sec,
    opened_at,
    closed_at,
    result,
    unknown_why,
    usual,
    usual_n,
    usual_rule,
    gap,
    recorded_at
) ON public.understanding_reply TO orion_readonly;
COMMIT;

-- Undo:
--   REVOKE SELECT ON public.understanding_reply FROM orion_readonly;
