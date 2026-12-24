-- What Orion may read of the five Understanding tables (Step 1a, issue #5159).
-- Tables: services/orion-sql-db/manual_migration_understanding_v1.sql. Apply after it.
--
-- The writer's own rights are not here: orion_durable_runs gets SELECT and INSERT on the five tables, and SELECT on journal_entries,
-- from config/integration/postgres_table_writers.yaml. The pull that merges it grants them (PR #5778).
-- orion_readonly (Orion): SELECT on every column, named one by one. No column holds an experiment arm. trigger_ref never names an
-- attention winner (attention_win_offer is closed to Orion while its test is blind): an away trigger is away:<start of the 6 hours>.
-- orion_readonly also gets three ids of world_pulse_read_seed, so Orion can check which reading a cited reading_turn event belongs
-- to (issue #5743). Never the whole table: pull_arm on it is an experiment arm.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
-- Apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_understanding.sql
-- Then:  python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.understanding_version FROM orion_readonly;
GRANT SELECT (
    version_id,
    parent_version_id,
    created_at,
    trigger_kind,
    trigger_ref,
    prime_state_ref,
    model_id,
    route,
    elapsed_ms,
    expectation_ids,
    claims_before,
    dropped_claims,
    refused_claims_by_reason,
    refused_carried_by_reason,
    refused_drops_by_reason,
    refused_citations_by_kind,
    concern_restatements,
    seen_by_kind,
    read_by_kind,
    unreadable_by_kind,
    too_old_by_kind,
    gathered_by_kind
) ON public.understanding_version TO orion_readonly;

REVOKE SELECT ON public.understanding_claim FROM orion_readonly;
GRANT SELECT (
    claim_id,
    version_id,
    claim_text,
    citations_json,
    concern_id,
    open_thread_ref,
    carried_from_claim_id,
    released_concern_id,
    concern_text,
    created_at
) ON public.understanding_claim TO orion_readonly;

REVOKE SELECT ON public.understanding_version_grade FROM orion_readonly;
GRANT SELECT (
    grade_event_id,
    version_id,
    grade_status,
    producer_model_id,
    judge_model_id,
    judge_role,
    grade_summary,
    lag_reason,
    thrown_out,
    thrown_out_at,
    thrown_out_reason,
    recorded_at
) ON public.understanding_version_grade TO orion_readonly;

REVOKE SELECT ON public.understanding_miss FROM orion_readonly;
GRANT SELECT (
    miss_id,
    created_at,
    trigger_kind,
    trigger_ref,
    outcome,
    detail,
    claims_before,
    dropped_claims,
    refused_claims_by_reason,
    refused_carried_by_reason,
    refused_drops_by_reason,
    refused_citations_by_kind,
    concern_restatements,
    seen_by_kind,
    read_by_kind,
    unreadable_by_kind,
    too_old_by_kind,
    gathered_by_kind
) ON public.understanding_miss TO orion_readonly;

REVOKE SELECT ON public.understanding_grader_check FROM orion_readonly;
GRANT SELECT (
    check_id,
    version_id,
    claim_id,
    wrong_event_id,
    producer_model_id,
    judge_model_id,
    judge_role,
    judge_verdict,
    pair_tier,
    wrong_event_kind,
    same_kind,
    hours_to_nearest_citation,
    arc_adjacent,
    evidence_sha256,
    checked_at
) ON public.understanding_grader_check TO orion_readonly;

GRANT SELECT (seed_id, request_id, trace_id) ON public.world_pulse_read_seed TO orion_readonly;
COMMIT;

-- Undo:
--   REVOKE SELECT (seed_id, request_id, trace_id) ON public.world_pulse_read_seed FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_version FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_claim FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_version_grade FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_miss FROM orion_readonly;
--   REVOKE SELECT ON public.understanding_grader_check FROM orion_readonly;
