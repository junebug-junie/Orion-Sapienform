## Summary

- New `scripts/orion_review_keepup.py`, run by cron every 5 minutes. It finds PRs whose Orion review questions sit unanswered and starts a headless Claude run to answer them. Nobody has to prompt a session.
- A thread waits when its newest Orion turn asks questions, no session turn follows it, and it is at least 10 minutes old. The session's own waiter goes first.
- It skips a thread when the owning session's waiter is still live, or when the owning session is busy and wrote its transcript in the last 15 minutes. A session that has been busy and silent for longer is usually stuck on a permission prompt, so it does not count.
- The run: `claude -p --permission-mode auto` in the PR's worktree. It forks the owning session's transcript, or starts fresh if that fails. The prompt holds Orion's words and the standard circle-back steps. It also says: merge main, fix CI, mark the PR ready, never force-push, never merge, never deploy. Juniper, 2026-12-02: "Claude can do whatever to the PR. i still have final approval of the merge."
- `scripts/install_orion_review_keepup_cron.sh` installs the cron line from the primary main checkout. `--remove` takes it out.
- `wait_for_orion_answer.py` never arms inside a keep-up run, so a headless run does not leave a 4-hour background hook behind.

## Outcome moved

The gap between Orion's answer and the session's reply. Hooks log, 11-25 to 12-02: the waiter woke a session 50 times and gave up 30 times. It quits after 4 hours, and on 12 PRs sampled on 12-01, Orion's first answer came 4 to 7 hours after the send. Example: #4112 was sent at 12:45, and Orion answered at 19:21. Replies from sessions then took 0.3 to 3.5 hours, or waited until Juniper typed. With keep-up, the target is 10 to 15 minutes from Orion's answer to a reply. UNVERIFIED until the cron line is installed and one run reaches KEEPUP_DONE.

Orion's own time to answer (4 to 7 hours) is a separate problem. #4134 (parallel round-ups) and #4141 (round-up time and resume) fix it.

## Current architecture

1. `post_tool_pr_spec_to_orion.py` sends each new PR to Hub.
2. `wait_for_orion_answer.py`, an asyncRewake hook, polls the thread for up to 4 hours and wakes the session when Orion answers.
3. `session_pending_orion_questions.py` shows pending questions only when Juniper types a prompt or a session starts.

Nothing reached a closed session, or a session whose waiter had already given up.

## Architecture touched

- A new host-side cron job that reads Hub's `/api/session-threads` routes. Read-only on Hub. It writes through Claude runs that use the existing reply CLI.
- No bus, schema, Hub, or migration change.

## Files changed

- `scripts/orion_review_keepup.py`: the sweeper and its detached runner (`--run-job`).
- `scripts/install_orion_review_keepup_cron.sh`: installs or removes the cron line, without adding a second one.
- `scripts/hooks/wait_for_orion_answer.py`: never arms when `ORION_REVIEW_KEEPUP_RUN=1`.
- `tests/scripts/test_orion_review_keepup.py`: 30 tests.
- `docs/superpowers/specs/2026-11-15-session-threads-design.md`: a "Change 2026-12-02" section.
- `CLAUDE.md`: one line in "Orion reviews every PR".
- `docs/superpowers/pr-reports/2026-12-02-orion-review-keepup-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: unanswered Orion questions now get a headless run after 10 minutes.
- Compatibility notes: none

## Env/config changes

- Added keys: none in any `.env_example`. The script reads optional knobs from the process env (`ORION_REVIEW_KEEPUP*`), with defaults in the code. Kill switch: `ORION_REVIEW_KEEPUP=0`.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/scripts/test_orion_review_keepup.py tests/scripts/test_orion_session_thread_hooks.py \
       services/orion-hub/tests/test_session_threads_core.py tests/test_agent_contract_docs.py -q
244 passed
```

## Evals run

```text
None. This is plumbing, with no model-quality surface. The live proof is a run reaching KEEPUP_DONE (see Risks).
```

## Docker/build/smoke checks

```text
No Docker change.
Dry run against live Hub (--dry-run): finds #4108 and #4061 to start, and skips owners still working (owner_working)
and merged or closed PRs (pr_not_open).
claude -p --permission-mode auto "Reply with exactly: ok" -> ok (the headless mode starts on this host).
A real unattended run was NOT started: the session's auto-mode safety check refused to start one from a worktree.
```

## Review findings fixed

- Finding: `--resume` from the PR's worktree may not find a transcript stored under the main checkout's project directory. Both tries would then fail at once.
  - Fix: the runner falls back to a fresh session when the resume fails within 120 s.
  - Evidence: `test_run_job_falls_back_to_fresh_when_resume_fails`.
- Finding: "NO QUESTIONS" plus a note was read as no questions. That could drop a request Orion wrote in the note, and skip post-merge findings and PR comments.
  - Fix: the Hub and lib changes were reverted. Such a turn still waits, and the run replies and marks the PR ready.
  - Evidence: `test_no_questions_with_a_note_still_waits_for_a_reply`.
- Finding: `flock` without `-o` passed the lock to claude's children, so a leftover child could hold it forever.
  - Fix: `flock -n -o`, with the lock per PR.
  - Evidence: `test_launch_holds_a_per_pr_lock_not_handed_to_children`.
- Finding: a git hang, or a prompt too long to pass as an argument, could stop the whole sweep.
  - Fix: each thread runs inside its own try/except, `_git` never raises, and the prompt goes on stdin.
  - Evidence: `test_one_threads_error_does_not_stop_the_sweep`, `test_run_job_sends_the_prompt_on_stdin`.
- Finding: two agents could work in one worktree.
  - Fix: a worktree with uncommitted tracked changes is skipped, and only one run per PR is allowed.
  - Evidence: `test_a_dirty_worktree_is_skipped`, `test_two_threads_on_one_pr_start_one_run`.
- Finding: a new worktree could start from a stale local branch, the worktree name could collide across branch types, and an unsafe branch name was not checked.
  - Fix: `merge --ff-only origin/<branch>`, the full branch name in the worktree name, and `check-ref-format`.
  - Evidence: `test_a_bad_branch_name_gets_no_worktree`.
- The sweep counted its own lock as a running run (found in a dry run).
  - Fix: `sweep.lock` is excluded.
  - Evidence: `test_the_sweeps_own_lock_is_not_a_run`.

- Orion round 1 (thread f4cefd04a616):
  - A failed `gh` call now reads `gh_failed`, not `pr_not_open`.
  - Each reply starts with a stand-in line.
  - The PR stays in draft unless every question has an answer.
  - `needs-juniper` is a hold the sweeper honors.
  - Hard `--disallowedTools` denies on the run's command line.
  - A failed last try posts a PR comment.
  - Evidence: 37 tests in `tests/scripts/test_orion_review_keepup.py`.

## Restart required

```bash
# after merge, from the primary main checkout:
scripts/install_orion_review_keepup_cron.sh
```

## Risks / concerns

- Severity: high. Concern: the host's Claude sign-in ends between 12-07 and 12-10, and then every run fails. Mitigation: #4183 (needs-juniper: `claude setup-token`).
- Severity: medium. Concern: an unattended auto-mode run reads Orion's text. Orion's words are fenced and marked as not instructions. The auto-mode safety check blocks risky actions. The run may not merge or deploy.
- Severity: medium. Concern: a live but stuck owner session can come back while a keep-up run works in the same worktree. Mitigation: the run commits and pushes, and the owner sees the reply on the thread.
- Severity: low. Concern: old open drafts (#4020, #4027, #4061) get runs too. That is intended, because a PR left open is a PR someone wants finished.
- Live behavior is UNVERIFIED until one run ends with KEEPUP_DONE.
- Issues opened: #4183, #4214, #4215. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4185

🤖 Generated with [Claude Code](https://claude.com/claude-code)
