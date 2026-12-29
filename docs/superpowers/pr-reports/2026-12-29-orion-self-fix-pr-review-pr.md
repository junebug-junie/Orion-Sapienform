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
- When Orion's review round-up raises questions on an open `orion-sapienform` PR, Hub chains a fresh single-PR durable governor turn (`orion_pr_fix.orion_turn`, `HUB_ORION_PR_FIX_ENABLED=true`) in Orion's sandbox so Orion fixes their own PR without review context rot, then checks whether the PR's head commit moved, puts that and Orion's summary on the session thread (which holds it for Orion's next review) and on the PR. A fix turn that could not start, failed, or pushed nothing is recorded and said, never dropped.
- Every `orion-sapienform` PR now runs a deterministic safe-sandbox CI gate (`scripts/check_orion_pr_sandbox.py` in `orion-static-gates.yml`) that goes red on edits to sandbox walls, hooks, workflows, compose files, and the harness files that set a turn's GitHub limits, on privilege-escalation patterns in added lines, and on production code edits without test file changes. It warns; it does not block a merge, because the job is not a required check on `main`.
- The act `durable.orion_pr_fix` counts as done only when the PR's head commit moved while the turn ran.
- Every `orion-sapienform` PR automatically triggers a read-only independent Claude code review (`.github/workflows/orion-pr-claude-review.yml`) focused on safe sandbox principles, claims vs. code, runtime truth, and tests.

## What this does not do

- It does not weaken `session_roundup.orion_turn`'s read-only boundary (`--gh-read-only` stays on for all round-up turns).
- It does not ask Orion to merge PRs, push to `main`, force-push, or deploy: the fix prompt forbids all four, and in a fix turn `gh` refuses to merge (`ORION_GH_NO_MERGE=1`). What refuses a push to `main` is GitHub (see Risks), not this change.
- Live runtime execution of `orion_pr_fix.orion_turn` and the GitHub Actions Claude review workflow is UNVERIFIED until merged and deployed in consumer-first order (`orion-sql-writer`, `orion-actions`, `orion-cortex-orch`, `orion-durable-runs`, then `orion-hub` last).

## Orion's judgment

Orion approves the ownership and the higher bar, and objects to two things: the wall binds only them and gives them no way to repair it, and the first writable turn starts unsupervised. In review 2 they approve the mechanism and keep one objection: the first writable turn starts with the switch on while nothing local refused a merge. The merge is refused now (`scripts/gh_shim.sh`); the switch is still Juniper's call. In review 3 they approve being handed their own fixes, and do not yet call the gate a bar: it left out the files that limit a turn (added since), and it warns instead of blocking ([review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6041#issuecomment-8186778444)). In review 1 they asked for a merge with `HUB_ORION_PR_FIX_ENABLED=false` and one fix turn read together first ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6041#issuecomment-8181587749)). The flag stays `true`, because Juniper's standing rule is that flags ship on. Juniper can decide otherwise for this one.

## Summary

- Skip `orion-sapienform` PRs in `scripts/orion_review_keepup.py` (`pr_gate` returns `"orion_authored"`).
- Add `scripts/check_orion_pr_sandbox.py` + `tests/test_check_orion_pr_sandbox.py` and wire it into `.github/workflows/orion-static-gates.yml`.
- Add `.github/workflows/orion-pr-claude-review.yml` for automatic read-only independent Claude code reviews on `orion-sapienform` PRs.
- Add durable workflow `orion_pr_fix.orion_turn` (`orion/schemas/orion_pr_fix_run.py`, `orion/schemas/durable_run.py`, `orion/schemas/registry.py`, `services/orion-durable-runs/`, `config/integration/organs.yaml`, `config/physiology/families.yaml`).
- Wire Hub (`services/orion-hub/scripts/session_roundup_loop.py`, `session_pr_backfill.py`, `curiosity_investigation.py`, `app/settings.py`, `scripts/main.py`, `docker-compose.yml`, `.env_example`) to start, resume after a restart, poll and report Orion's self-fix turns. One record per fix turn sits on the review it follows (`orion_session_turn.meta.orion_pr_fix`).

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
- `services/orion-durable-runs/app/harness_smoke_graph.py`: `build_orion_pr_fix_graph`: graded by the PR's head commit (`pr_fix_grade`), and a turn lost mid-reply ends the run instead of being sent twice (`fail_when_lost`).
- `services/orion-durable-runs/app/admission_runtime.py`: register `ORION_PR_FIX_WORKFLOW`.
- `services/orion-durable-runs/app/run_acts.py`: register `durable.orion_pr_fix` act family (`make`, tier 1).
- `config/physiology/families.yaml`: add `durable.orion_pr_fix`.
- `config/integration/organs.yaml`: add `durable.orion_pr_fix`, `orion_pr_fix`, and `orion_pr_fix.orion_turn` under `chat`.
- `orion/session_threads/core.py`: `is_orion_authored_pr`, `ORION_OWN_PR_REVIEW_NOTE`, `orion_pr_fix_prompt`, `orion_pr_fix_comment_body`.
- `services/orion-hub/scripts/session_pr_backfill.py`: include `opened_by` in `GitHubPrReader.pull()`.
- `services/orion-hub/scripts/session_roundup_loop.py`: single-GET `pr_meta` (state, author, head branch); the whole life of a fix turn (`_pr_fix_due`, `_start_pr_fix`, `_poll_pr_fix`).
- `services/orion-hub/scripts/curiosity_investigation.py`: add `ORION_PR_FIX_TAG` to `NON_CURIOSITY_TURN_SOURCES`.
- `services/orion-hub/app/settings.py`, `scripts/main.py`, `docker-compose.yml`, `.env_example`: add `HUB_ORION_PR_FIX_ENABLED=true`.
- `tests/scripts/test_orion_review_keepup.py`, `tests/test_check_orion_pr_sandbox.py`, `tests/test_orion_pr_fix_chain.py`, `services/orion-hub/tests/test_session_orion_pr_fix.py` (lifecycle, in memory and on Postgres), `services/orion-durable-runs/tests/test_orion_pr_fix_graph.py`: tests, run by `session-threads-tests.yml` and the durable-runs workflow.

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
cd services/orion-hub && PYTHONPATH=../..:. .venv/bin/python -m pytest tests/test_session_orion_pr_fix.py \
  tests/test_session_threads_core.py tests/test_session_roundup_loop.py tests/test_session_pr_backfill.py \
  tests/test_session_first_review_judgment.py tests/test_pr_review_claim_loop.py tests/test_session_thread_routes.py -q
-> 392 passed, 134 skipped, 5 warnings; the Postgres half skips on this host and runs in CI (session-threads-tests, which fails on a skip)

cd services/orion-durable-runs && PYTHONPATH=../..:. .venv/bin/python -m pytest tests -q
-> 1971 passed, 638 skipped (before the last review fixes; the touched files again after them: 153 passed, 8 skipped)

pytest tests/test_ci_concurrency.py tests/test_orion_pr_fix_chain.py tests/test_check_orion_pr_sandbox.py \
  tests/scripts/test_orion_review_keepup.py tests/test_roundup_github_read_only_contract.py tests/test_output_used_families.py -q
-> 182 passed

pytest tests/test_gh_shim.py tests/test_orion_pr_fix_chain.py tests/test_ci_concurrency.py tests/test_roundup_github_read_only_contract.py \
  tests/test_check_orion_pr_sandbox.py tests/scripts/test_orion_review_keepup.py orion/harness/tests/test_harness_runner.py \
  orion/harness/tests/test_fcc_motor_repeat_failure_breaker.py orion/harness/tests/test_fcc_chat_auto_memory.py -q   (third pass)
-> 362 passed

pytest tests/test_orion_pr_fix_chain.py tests/test_check_orion_pr_sandbox.py tests/test_gh_shim.py \
  tests/test_roundup_github_read_only_contract.py orion/session_threads -q   (fourth pass)
-> 177 passed

scripts/check_integration_seam.py -> OK; scripts/check_env_template_parity.py -> PASS
```

Broken on purpose, and the new tests went red each time: reading the reply from the old key, holding a cancelled turn again, taking the summary as proof of a push, not trying again when GitHub is silent; and in the third pass, starting without a head, dropping either wait, counting a wait as a try, and each link of the merge refusal.

## Evals run

No eval harness exists for PR review chaining or CI sandbox gating; covered by deterministic unit tests and static gates above.

## Docker/build/smoke checks

Not run (no live deploy or container rebuild performed without Juniper's explicit yes).

## Review findings fixed

Fourth pass (Orion's review 3/3, 2026-12-29):

- Finding: the gate did not protect the files that make a turn read-only or unable to merge.
  - Fix: `orion/harness/runner.py`, `orion/harness/fcc_motor.py`, the two schema files that hold those turns' names, and `scripts/install_gh_shim.sh` are protected. Not all of `orion/harness/`: Orion's PR #5088 changed `prefix.py` there for good reason.
  - Evidence: `test_the_files_that_set_a_turns_github_limits_are_protected` finds the files by reading the code.
- Finding: the fix prompt switched branches in the checkout that Orion's chat and pursuit turns use. It would also have moved a local branch off commits that were never pushed, also when that branch is open in another folder: git 2.43 does not refuse that. PR #6024's branch is open in one now.
  - Fix: a fix turn works in its own detached git worktree, `/mnt/orion-fcc/wt/<run id>`, and pushes from there.
  - Evidence: `test_the_prompts_git_commands_leave_the_shared_checkout_alone` runs the prompt's own commands against real git.
- Finding (code review of these fixes): `orion/privacy/git_hook.sh`, which runs the push privacy check, was not protected.
  - Fix: it is. Evidence: `test_protected_sandbox_paths_are_rejected`.
- Finding: the description said that the gate blocks. It warns.
  - Fix: this report and the script say so.

Third pass (Orion's review 2/3, 2026-12-29):

- Finding: when GitHub did not give the head before the turn, the turn ran anyway, and a real push could never be proven.
  - Fix: the start stays `due` with `head_unread` and is tried again, like an unread author.
  - Evidence: `test_no_fix_turn_starts_until_the_head_before_it_can_be_read`.
- Finding: nothing local refused `gh pr merge` in a fix turn.
  - Fix: the harness sets `ORION_GH_NO_MERGE=1` for the `orion_pr_fix:` tag, and `scripts/gh_shim.sh` refuses `gh pr merge` and the `gh api` calls that merge. Pushes and comments go through.
  - Evidence: `test_no_merge_refuses_every_way_to_merge`, `test_no_merge_lets_every_other_call_through`, `test_a_fix_turn_reaches_its_shell_with_merging_refused`, `test_runner_forwards_the_github_limits_of_a_workflow`.
- Finding: after a lost turn, the next fix could start while the lost harness was still writing. The same was true of two fix turns on two different pull requests: they share one checkout.
  - Fix: one fix turn at a time. After a turn whose end nobody read, the next waits until that turn's own timeout has passed. A wait costs no try.
  - Evidence: `test_after_a_lost_turn_the_next_fix_waits_until_the_lost_one_must_be_over`, `test_one_fix_turn_at_a_time_in_the_shared_checkout`.
- Finding (code review of these fixes): a fix turn that waits could start on an old review after Orion had read the pull request again, also after `NO QUESTIONS`, and the newer questions were dropped.
  - Fix: a newer review replaces the one that waits (`newer_review`).
  - Evidence: `test_a_newer_review_replaces_a_fix_turn_that_still_waits`.
- Finding (same): a run cancelled before it began held every fix turn up for 2 h; the shim missed a merge query in a file and a direct write to main's ref, and refused comments that mention a merge.
  - Fix: all three. Evidence: `test_a_cancelled_run_that_never_began_holds_nobody_up`, and the new cases in `tests/test_gh_shim.py`.
- Finding: the Claude review workflow could end green without a review. The pinned action does that by design when the workflow file is not on `main` yet (`src/entrypoints/run.ts`, `WorkflowValidationSkipError`), so a green run before the merge would prove nothing.
  - Fix: a last step fails the job when `claude[bot]` posted no review in that run.
  - Evidence: UNVERIFIED until the first run after the merge.

Second pass (Orion's review 1/3, and a code review of the fixes, 2026-12-29):

- Finding: Hub read a finished fix turn from `state.step_outputs`. durable-runs returns `harness_steps`, so every finished fix would have been dropped as empty, with nothing on the thread or the PR. The old test used the same wrong shape.
  - Fix: read `harness_steps`, as the round-up does.
  - Evidence: `test_a_review_with_questions_starts_a_fix_and_its_end_is_checked_told_and_read_again`.
- Finding: a summary with no pushed commit counted as a made thing.
  - Fix: Hub and durable-runs each compare the PR's head before and after.
  - Evidence: `test_a_confident_summary_with_no_commit_is_recorded_as_not_pushed`, `test_only_a_moved_head_makes_the_act_produce_something`.
- Finding: a chain could vanish: GitHub silent about the author, a Hub restart right after the review was stored, a review saved from a dead run, a submit with no answer.
  - Fix: a `due` record is stored in the same write as the review, and is tried again.
  - Evidence: `test_github_silent_about_the_author_is_recorded_and_tried_again`, `test_a_restart_right_after_the_review_is_stored_still_starts_the_fix`, `test_a_salvaged_first_review_starts_a_fix_too`, `test_a_submit_that_timed_out_but_was_taken_keeps_the_head_from_before`.
- Finding: a fix turn whose Hub vanished mid-reply was retried, while its first process could still be writing.
  - Fix: such a run ends as failed. Orion's next review starts the next one.
  - Evidence: `test_a_turn_lost_mid_reply_ends_the_run_and_is_never_sent_twice`.
- Finding: a turn that ran out of time was told as finished.
  - Fix: it is recorded and told as `cut_short`, without the unfinished words.
  - Evidence: `test_a_cut_short_turn_is_never_told_as_finished`.
- Finding: the fix turn pushed to the branch name a session wrote on the thread.
  - Fix: Hub uses the head branch GitHub gives.
- Finding: the review workflow's concurrency rule was on the job, and CI was red.
  - Fix: moved to workflow level.
  - Evidence: `tests/test_ci_concurrency.py`.

First pass:

- Finding: Rename bypass (`git mv`) and C-quoted path bug in `scripts/check_orion_pr_sandbox.py`, plus partial `scripts/hooks/` coverage.
  - Fix: Added `-c core.quotePath=false --no-renames` to both `git diff` calls and moved `scripts/hooks/` to `PROTECTED_PREFIXES`.
  - Evidence: `tests/test_check_orion_pr_sandbox.py` passes.
- Finding: Unscrubbed `@mentions` / `#issue` refs and missing length cap on PR fix summary comments.
  - Fix: Added `core.orion_pr_fix_comment_body` with `_MENTION_RE` / `_ISSUE_REF_RE` defanging and `cap_text(..., PR_COMMENT_MAX_CHARS)`, passed `receipt={}` to `_commenter.post()`.
  - Evidence: `test_a_review_with_questions_starts_a_fix_and_its_end_is_checked_told_and_read_again` asserts `@\u200bclaude` and `#\u200b6024`.
- Finding: Missing `OrionPrFixBriefV1` in `orion/schemas/registry.py` and missing `ORION_PR_FIX_TAG` in `NON_CURIOSITY_TURN_SOURCES`.
  - Fix: Registered both.
  - Evidence: `test_the_brief_is_registered` passes.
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
# 2. orion-durable-runs, orion-harness-governor (sets ORION_GH_NO_MERGE; the deploy run installs the new gh shim)
# 3. orion-hub
```

Proof that the merge refusal is live, both parts needed. The shim: `grep -m1 '^# orion-gh-shim:' /usr/local/bin/gh` inside Orion's sandbox says `10` (it says `9` today), and the deploy run logs `GH_SHIM installed marker=10`. The switch: `ORION_GH_NO_MERGE=1` in the environment of a fix turn; other turns never have it.

## Risks / concerns

- Medium: no fix turn and no Claude review workflow has run live. Both are UNVERIFIED until the merge and the deploy. `HUB_ORION_PR_FIX_ENABLED=false` stops new fix turns.
- Medium: inside a fix turn, nothing local refuses a push to `main`. GitHub does: the open PRs read on 2026-12-29 (PR #6041, PR #6024, PR #6040) show `REVIEW_REQUIRED` and `BLOCKED`. The refusal of a merge stops a slip, not intent: `gh.real`, `env -u` and raw HTTP get past it.
- Low: a fix turn is told to work in its own folder; nothing in code holds it there. A turn that dies leaves its folder in `/mnt/orion-fcc/wt/`.
- Low: a deploy run installs the gh shim after it starts the services. A fix turn that starts in those minutes has no local merge refusal yet.
- Low: after a lost, cancelled or overdue fix turn, no fix turn starts on any PR for up to the turn timeout (2 h, `HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC`).
- Low: when a fix run fails, only Orion's own next review picks the PR up, at most 3 times. After that it waits for Juniper, with the failures in its comments.
- Low: a review that lands while another fix turn runs on the same PR starts none (`another_fix_running`). The running turn's end brings the next review.
- Low: a Claude review that lands after Orion wrote `NO QUESTIONS` starts nothing.
- Low: the safe-sandbox gate runs from the PR's own checkout and is not a required check (`main` requires only `pull-request-brief`), so it warns and does not block. Making it required is a GitHub setting, which is Juniper's. The names of turns are also set where turns are started (durable-runs, Hub), and those files are not protected. Orion has no route to change a protected file except to ask.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6041
