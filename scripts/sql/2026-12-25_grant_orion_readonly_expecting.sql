-- What Orion may read of Expecting and of what came of their replies (mind design steps 3 and 4, issue #5159).
-- Tables: services/orion-sql-db/manual_migration_mind_expectation_v1.sql and manual_migration_understanding_answers_v1.sql. Apply after both.
--
-- The writers' own rights are not here: orion_prediction and orion_durable_runs get theirs from config/integration/postgres_table_writers.yaml,
-- and the pull that merges it grants them.
-- orion_readonly (Orion): SELECT on every column, named one by one. No column holds an experiment arm: picture_shown says which of the two
-- questions a row answers, and both were asked in the open.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_expecting.sql
-- Then:  python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.mind_expectation FROM orion_readonly;
GRANT SELECT (
    expectation_id,
    pair_id,
    run_id,
    version_id,
    picture_shown,
    item_key,
    family,
    item_text,
    act_id,
    orion_can_cause,
    usual,
    usual_n,
    word,
    stated_p,
    reason,
    claims,
    model_id,
    placed_at,
    deadline
) ON public.mind_expectation TO orion_readonly;

REVOKE SELECT ON public.mind_expectation_result FROM orion_readonly;
GRANT SELECT (
    expectation_id,
    result,
    unknown_why,
    seen_ref,
    surprise,
    weight,
    settled_at
) ON public.mind_expectation_result TO orion_readonly;

REVOKE SELECT ON public.understanding_miss_answer FROM orion_readonly;
GRANT SELECT (
    answer_id,
    run_id,
    claim_id,
    root_claim_id,
    expectation_ids,
    answer,
    reason,
    refused,
    new_claim_id,
    record_before,
    closed,
    created_at
) ON public.understanding_miss_answer TO orion_readonly;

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
    gap,
    recorded_at
) ON public.understanding_reply TO orion_readonly;
COMMIT;

-- Undo:
--   REVOKE SELECT ON public.mind_expectation FROM orion_readonly;
--   REVOKE SELECT ON public.mind_expectation_result FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_miss_answer FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_reply FROM orion_readonly;
