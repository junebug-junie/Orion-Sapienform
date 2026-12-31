-- What Orion may read of how their claims look ahead, and of what they said about the guesses that went wrong (issue #5159).
-- Tables: services/orion-sql-db/manual_migration_understanding_v2_expecting.sql. Apply after it. The guesses and their results are
-- in 2026-12-25_grant_orion_readonly_mind_expectation.sql.
--
-- The writer's own rights are not here: orion_durable_runs gets them from config/integration/postgres_table_writers.yaml at the pull.
-- orion_readonly (Orion): SELECT on every column, named one by one. No column holds an experiment arm.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
-- Apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_understanding_expecting.sql
-- Then:  python3 scripts/check_orion_readonly_blind_live.py --grants
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    expects,
    expect_by,
    ends_when
) ON public.understanding_claim TO orion_readonly;

REVOKE SELECT ON public.understanding_miss_answer FROM orion_readonly;
GRANT SELECT (
    answer_id,
    expectation_id,
    root_claim_id,
    run_id,
    shown_count,
    answer,
    reason,
    new_claim_id,
    record_before,
    wake_line,
    answered_at
) ON public.understanding_miss_answer TO orion_readonly;
COMMIT;
