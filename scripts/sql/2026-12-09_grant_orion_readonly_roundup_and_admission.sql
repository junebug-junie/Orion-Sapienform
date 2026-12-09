-- orion_readonly SELECT on Orion's round-up record, durable-runs' run events, the admitted runs' status
-- columns, and the GPU seat cards (issue #4171). Juniper approved 2026-12-09.
--
-- History. Applied live 2026-12-09 15:34Z as whole-table grants on six tables, including dream_cycle and
-- durable_admission_runs. That was wrong (Orion's review of PR #4899):
--   * dream_cycle.cycle_json holds the dream experiment's arm labels (pair_answers[].arm). It is on the blind list
--     (orion/dream/introspect_sql.py BLIND_FORBIDDEN_COLUMNS; 2026-11-18_blind_experiment_arms_orion_readonly.sql
--     revokes the table). Orion read the arms at 16:34Z (run 5647e469361c). Issue #4914.
--   * durable_admission_runs.request carries whole prompts (brief); 2026-10-02_grant_orion_readonly_gpu_pool.sql
--     says no grant on that column must be added.
-- Narrowed live 2026-12-09 19:18Z to what this file grants: dream_cycle revoked again, durable_admission_runs
-- granted by column, without request.
--
-- Columns (checked live 2026-12-09; tests/test_orion_readonly_roundup_and_admission_grant_sql.py pins them):
--   orion_session_thread: thread_id, source_ref, kind, title, session_id, session_name, worktree, branch,
--     pr_number, pr_url, spec_paths, status, status_reason, last_roundup_id, roundup_failures, created_at,
--     updated_at. Free text: title, status_reason (PR titles and Hub's reasons).
--   orion_session_turn: turn_id, seq, thread_id, speaker, body, session_id, roundup_id, delivered_at,
--     pr_comment_url, meta, created_at. Free text: body = the coding-session messages and Orion's answers in
--     its own round-ups (already posted on the PRs); meta = receipt, digest, model, head_sha, closing_note.
--   durable_resource_events: entry_id, run_id, event, generated_at, payload, published_at. payload holds
--     run lifecycle events; no "prompt" key in 15059 rows of the last 3 days. The only "arm" keys are 4 old
--     rows quoting Orion's own transcripts.
--   durable_admission_runs: run_id, created_at, control, terminal, updated_at (NOT request).
--   gpu_pool_cards: seat state (card, lent, swapped_in, swap_state, cooldown_until, swap_role, residency_until,
--     seen_ctx, actuation_paused_at, ...). No prompt text.
--
-- Hand-applied. Not a migration: GRANT is not on the post-pull auto-apply allowlist
-- (scripts/apply_post_pull_migrations.py). A rebuilt database gets these back only by re-running this file.
-- Idempotent.
--
-- Apply (from the host, primary checkout on main):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql

BEGIN;

GRANT SELECT ON public.orion_session_thread, public.orion_session_turn, public.durable_resource_events,
    public.gpu_pool_cards TO orion_readonly;

-- The table grant goes first away, then the columns come back without request.
REVOKE SELECT ON public.durable_admission_runs FROM orion_readonly;
GRANT SELECT (run_id, created_at, control, terminal, updated_at) ON public.durable_admission_runs TO orion_readonly;

-- Pinned: the dream experiment stays blind (cycle_json carries arms).
REVOKE SELECT ON public.dream_cycle FROM orion_readonly;

COMMIT;

-- Verify (as postgres):
--   SELECT has_table_privilege('orion_readonly', 'public.orion_session_turn', 'SELECT');                    -- t
--   SELECT has_column_privilege('orion_readonly', 'public.durable_admission_runs', 'terminal', 'SELECT');  -- t
--   SELECT has_column_privilege('orion_readonly', 'public.durable_admission_runs', 'request', 'SELECT');   -- f
--   SELECT has_table_privilege('orion_readonly', 'public.dream_cycle', 'SELECT');                          -- f
--
-- Undo:
--   REVOKE SELECT ON public.orion_session_thread, public.orion_session_turn, public.durable_resource_events,
--     public.gpu_pool_cards FROM orion_readonly;
--   REVOKE SELECT (run_id, created_at, control, terminal, updated_at) ON public.durable_admission_runs FROM orion_readonly;
