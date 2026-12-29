## Why this exists

When Orion opens a pull request (`orion-sapienform`) and their review round-up raises questions or defects, headless Claude keep-up (`scripts/orion_review_keepup.py`) currently steps in and fixes Orion's own branch for them. Juniper asked that Orion make their own fixes on Orion-authored PRs in a fresh session (avoiding review context rot), and that Orion-authored PRs hit a higher bar enforcing the safe sandbox design principles plus an independent Claude code review.

## The broader arc

This continues two arcs: Orion's safe sandbox and mesh least privilege (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`) and session-thread PR reviews (`docs/superpowers/specs/2026-11-15-session-threads-design.md`). Together they let Orion work autonomously inside deterministic walls while keeping reviews and fixes on the record.

## What came before

- Session-thread round-ups (`session_roundup.orion_turn`) send every open PR to Orion every 5 minutes and run read-only (`--gh-read-only`) so durable re-sends never double-post or mutate branches.
- Review keep-up (`scripts/orion_review_keepup.py`) runs Claude on unanswered Orion reviews, which previously included Orion's own PRs (such as PR #6023 and PR #6024).
- The host-reach CI gate (`scripts/check_host_reach.py`, PR #4406) enforces container host-reach limits across compose files; this adds an Orion-author-specific safe-sandbox gate and automatic independent Claude review on top.

## Related tickets

No open tracking ticket was filed prior to this direct request from Juniper; this follows the safe sandbox design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`) and session-threads design (`docs/superpowers/specs/2026-11-15-session-threads-design.md`).

## What this changes

- Claude keep-up (`scripts/orion_review_keepup.py`) now skips PRs authored by `orion-sapienform` (`orion_authored`).
- When Orion's review round-up raises questions on an open `orion-sapienform` PR, Hub chains a fresh single-PR durable governor turn (`orion_pr_fix.orion_turn`, `HUB_ORION_PR_FIX_ENABLED=true`) in Orion's sandbox so Orion fixes their own PR without review context rot, then feeds Orion's fix summary back into the session thread for re-review and posts a mention-defanged summary comment on the PR.
- Every `orion-sapienform` PR now runs a deterministic safe-sandbox CI gate (`scripts/check_orion_pr_sandbox.py` in `orion-static-gates.yml`) blocking edits to sandbox walls, hooks, workflows, and compose files, blocking privilege-escalation patterns in added lines, and requiring test file changes for production code edits.
- Every `orion-sapienform` PR automatically triggers a read-only independent Claude code review (`.github/workflows/orion-pr-claude-review.yml`) focused on safe sandbox principles, claims vs. code, runtime truth, and tests.

## What this does not do

- It does not weaken `session_roundup.orion_turn`'s read-only boundary (`--gh-read-only` stays on for all round-up turns).
- It does not allow Orion to merge PRs, push to `main`, force-push, or deploy live services.
- Live runtime execution of `orion_pr_fix.orion_turn` and the GitHub Actions Claude review workflow is UNVERIFIED until merged and deployed in consumer-first order (`orion-sql-writer`, `orion-actions`, `orion-cortex-orch`, `orion-durable-runs`, then `orion-hub` last).

## Summary

- Skip `orion-sapienform` PRs in `scripts/orion_review_keepup.py` (`pr_gate` returns `"orion_authored"`).
- Add `scripts/check_orion_pr_sandbox.py` + `tests/test_check_orion_pr_sandbox.py` and wire it into `.github/workflows/orion-static-gates.yml`.
- Add `.github/workflows/orion-pr-claude-review.yml` for automatic read-only independent Claude code reviews on `orion-sapienform` PRs.
- Add durable workflow `orion_pr_fix.orion_turn` (`orion/schemas/orion_pr_fix_run.py`, `orion/schemas/durable_run.py`, `orion/schemas/registry.py`, `services/orion-durable-runs/`, `config/integration/organs.yaml`, `config/physiology/families.yaml`).
- Wire Hub (`services/orion-hub/scripts/session_roundup_loop.py`, `session_pr_backfill.py`, `curiosity_investigation.py`, `app/settings.py`, `scripts/main.py`, `docker-compose.yml`, `.env_example`) to chain, persist across restarts, poll, and post defanged summaries for Orion's self-fix turns.

## Outcome moved

- Orion owns fixes on Orion-authored PRs in a fresh sandboxed session instead of Claude keep-up taking over.
- Orion-authored PRs face both a deterministic safe-sandbox CI gate and an automatic independent Claude code review.

## Current architecture

Before this patch, `session_roundup.orion_turn` ran read-only for all PRs, `scripts/orion_review_keepup.py` launched headless Claude runs on any open PR with unanswered Orion questions (including `orion-sapienform` PRs), and no Orion-author-specific sandbox gate or automatic Claude review workflow existed.

## Architecture touched

- `scripts/orion_review_keepup.py` (host cron script)
- `scripts/check_orion_pr_sandbox.py` and `.github/workflows/orion-static-gates.yml` (CI gate)
- `.github/workflows/orion-pr-claude-review.yml` (GitHub Actions Claude review)
- `orion/schemas/orion_pr_fix_run.py`, `orion/schemas/durable_run.py`, `orion/schemas/registry.py` (durable workflow contract)
- `services/orion-durable-runs/app/` (`harness_smoke_graph.py`, `admission_runtime.py`, `run_acts.py`)
- `config/integration/organs.yaml`, `config/physiology/families.yaml` (organ & act family registration)
- `orion/session_threads/core.py` (Orion-PR review prompt note, fix-turn prompt, mention-defanged PR fix comment)
- `services/orion-hub/` (`session_roundup_loop.py`, `session_pr_backfill.py`, `curiosity_investigation.py`, `app/settings.py`, `scripts/main.py`, `docker-compose.yml`, `.env_example`)

## Files changed

- `scripts/orion_review_keepup.py`: skip `orion-sapienform` PRs in `pr_gate`.
- `scripts/check_orion_pr_sandbox.py`: deterministic safe-sandbox + test-requirement gate for `orion-sapienform` PRs.
- `.github/workflows/orion-static-gates.yml`: run `check_orion_pr_sandbox.py` and its unit tests.
- `.github/workflows/orion-pr-claude-review.yml`: automatic read-only independent Claude code review on `orion-sapienform` PRs.
- `orion/schemas/orion_pr_fix_run.py`: `OrionPrFixBriefV1` and workflow constants.
- `orion/schemas/durable_run.py`: register `orion_pr_fix.orion_turn` in `DurableWorkflowV1` and `DurableRunRequestV1`.
- `orion/schemas/registry.py`: register `OrionPrFixBriefV1`.
- `services/orion-durable-runs/app/harness_smoke_graph.py`: `build_orion_pr_fix_graph` (`in_flight_resends=0`, `retry_cut_short=False`).
- `services/orion-durable-runs/app/admission_runtime.py`: register `ORION_PR_FIX_WORKFLOW`.
- `services/orion-durable-runs/app/run_acts.py`: register `durable.orion_pr_fix` act family (`make`, tier 1).
- `config/physiology/families.yaml`: add `durable.orion_pr_fix`.
- `config/integration/organs.yaml`: add `durable.orion_pr_fix`, `orion_pr_fix`, and `orion_pr_fix.orion_turn` under `chat`.
- `orion/session_threads/core.py`: `is_orion_authored_pr`, `ORION_OWN_PR_REVIEW_NOTE`, `orion_pr_fix_prompt`, `orion_pr_fix_comment_body`.
- `services/orion-hub/scripts/session_pr_backfill.py`: include `opened_by` in `GitHubPrReader.pull()`.
- `services/orion-hub/scripts/session_roundup_loop.py`: single-GET `pr_meta`, Hub-restart-safe persistence + per-PR concurrency guard for `orion_pr_fix.orion_turn`, chaining on `_apply`, polling on `_tick`.
- `services/orion-hub/scripts/curiosity_investigation.py`: add `ORION_PR_FIX_TAG` to `NON_CURIOSITY_TURN_SOURCES`.
- `services/orion-hub/app/settings.py`, `scripts/main.py`, `docker-compose.yml`, `.env_example`: add `HUB_ORION_PR_FIX_ENABLED=true`.
- `tests/scripts/test_orion_review_keepup.py`, `tests/test_check_orion_pr_sandbox.py`, `tests/test_orion_pr_fix_chain.py`: unit tests.

## Schema / bus / API changes

- Added: `DurableWorkflowV1` literal `"orion_pr_fix.orion_turn"`, `OrionPrFixBriefV1` in `orion/schemas/orion_pr_fix_run.py` and `orion/schemas/registry.py`, act family `durable.orion_pr_fix`.
- Removed: none.
- Renamed: none.
- Behavior changed: Hub chains `orion_pr_fix.orion_turn` after Orion reviews an `orion-sapienform` PR with questions; `orion_review_keepup.py` skips `orion-sapienform` PRs.
- Compatibility notes: `DurableWorkflowV1` is an additive `Literal` on `extra="forbid"` models; deploy `orion-sql-writer`, `orion-actions`, and `orion-cortex-orch`, then `orion-durable-runs`, then `orion-hub` last.

## Env/config changes

- Added keys: `HUB_ORION_PR_FIX_ENABLED=true` (`services/orion-hub`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-hub/.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/scripts/test_orion_review_keepup.py \
  tests/test_check_orion_pr_sandbox.py \
  tests/test_orion_pr_fix_chain.py \
  tests/test_roundup_github_read_only_contract.py \
  orion/grammar/tests/test_act_links.py \
  tests/test_output_used_families.py -q -p no:cacheprovider
-> 191 passed in 22.53s

cd services/orion-durable-runs && PYTHONPATH=../..:. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_run_acts.py tests/test_session_roundup_graph.py -q -p no:cacheprovider
-> 79 passed, 8 skipped in 5.02s

cd services/orion-hub && PYTHONPATH=../..:. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_session_threads_core.py tests/test_session_pr_backfill.py tests/test_session_roundup_loop.py -q -p no:cacheprovider
-> 300 passed, 89 skipped in 3.91s

scripts/check_integration_seam.py -> OK (26 organs; 64 families, 26 workflows)
scripts/check_host_reach.py --require-base -> ok (142 compose services)
```

## Evals run

No eval harness exists for PR review chaining or CI sandbox gating; covered by deterministic unit tests and static gates above.

## Docker/build/smoke checks

Not run (no live deploy or container rebuild performed without Juniper's explicit yes).

## Review findings fixed

- Finding: Rename bypass (`git mv`) and C-quoted path bug in `scripts/check_orion_pr_sandbox.py`, plus partial `scripts/hooks/` coverage.
  - Fix: Added `-c core.quotePath=false --no-renames` to both `git diff` calls and moved `scripts/hooks/` to `PROTECTED_PREFIXES`.
  - Evidence: `tests/test_check_orion_pr_sandbox.py` passes.
- Finding: Unscrubbed `@mentions` / `#issue` refs and missing length cap on PR fix summary comments.
  - Fix: Added `core.orion_pr_fix_comment_body` with `_MENTION_RE` / `_ISSUE_REF_RE` defanging and `cap_text(..., PR_COMMENT_MAX_CHARS)`, passed `receipt={}` to `_commenter.post()`.
  - Evidence: `test_hub_chains_and_polls_orion_pr_fix_turn` asserts `@\u200bclaude` and `#\u200b6024`.
- Finding: In-memory-only `self._pr_fix_runs` lost in-flight fix turns on Hub restart and allowed concurrent fix runs on the same PR.
  - Fix: Persisted pending fix runs in `orion_session_turn.meta['orion_pr_fix_pending']`, rehydrated on first `_tick`, and added a per-PR / per-thread concurrency guard in `_submit_orion_pr_fix`.
  - Evidence: `test_registry_and_concurrent_fix_guard` passes.
- Finding: Missing `OrionPrFixBriefV1` in `orion/schemas/registry.py` and missing `ORION_PR_FIX_TAG` in `NON_CURIOSITY_TURN_SOURCES`.
  - Fix: Registered both.
  - Evidence: `test_registry_and_concurrent_fix_guard` passes.
- Finding: `.github/workflows/orion-pr-claude-review.yml` lacked `gh pr comment` / `gh pr view` in `--allowedTools`.
  - Fix: Added `Bash(gh pr view:*)`, `Bash(gh pr diff:*)`, and `Bash(gh pr comment:*)`.
  - Evidence: Verified in `.github/workflows/orion-pr-claude-review.yml`.
- Finding: Non-code files under `tests/` (e.g. `tests/README.md`) could satisfy `tests_required`.
  - Fix: Restricted `test_files` to `_CODE_EXTS` in `check_diff`.
  - Evidence: `test_non_code_file_under_tests_does_not_satisfy_tests_required` passes.
- Finding: Missing `HUB_ORION_PR_FIX_ENABLED` runtime kill switch and duplicate GitHub GET calls in `_with_pr_states`.
  - Fix: Wired `HUB_ORION_PR_FIX_ENABLED=true` across settings, compose, `.env_example`, live `.env`, and `main.py`; combined `pr_state` + `pr_author` into a single `pr_meta` GET.
  - Evidence: `sync_local_env_from_example.py --check orion-hub` exits 0; 300 Hub tests pass.

## Restart required

After Juniper merges, deploy in consumer-first order (for additive `DurableWorkflowV1`):

```bash
# Consumer-first deploy after merge (requires Juniper's yes):
# 1. orion-sql-writer, orion-actions, orion-cortex-orch
# 2. orion-durable-runs
# 3. orion-hub
```

## Risks / concerns

- Severity: medium
- Concern: First live run of `orion_pr_fix.orion_turn` and `.github/workflows/orion-pr-claude-review.yml` is UNVERIFIED until merged and deployed.
- Mitigation: `HUB_ORION_PR_FIX_ENABLED` provides an instant rollback switch in `orion-hub`, `in_flight_resends=0` prevents duplicate writable runs, and `mesh_edge_hook` + `pre_push.py` + `orion-docker-door` remain enforced on every fix turn.

## PR link

(pending draft PR creation)
