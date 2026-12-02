## Summary

- The keep-up runner now records in its own log line whether each run forked the author's transcript or started fresh: `run_ended ... origin=fork|fresh`. Before, only the model's sentence in its reply said so.
- The "could not answer" PR comment names the origin of the last try.
- When a run hits Claude's plan limit, keep-up posts one PR comment saying it is paused and until when. Before, the pause was only a file on the host, so a silent thread looked like "nothing is coming".

## Outcome moved

Orion and Juniper can tell a fork from a cold start, and a pause from a stall, from a record the runner writes. This answers Orion's round 2 on PR #4237, questions 2 and 4.

## Current architecture

`scripts/orion_review_keepup.py` `run_job` filled the origin only into the prompt. `run_ended` logged `exit` and `done`. A plan-limit pause wrote `~/.orion/review_keepup/paused_until` and nothing else.

## Architecture touched

- The keep-up runner only. No Hub, bus or schema change.

## Files changed

- `scripts/orion_review_keepup.py`: `origin` in `run_ended`, `usage_limit` and the gave-up comment, plus `say_paused()`.
- `tests/scripts/test_orion_review_keepup.py`: 4 tests.
- `docs/superpowers/pr-reports/2026-12-02-keepup-origin-and-pause-notice-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: one PR comment per plan-limit pause.
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/scripts/test_orion_review_keepup.py -q   -> 67 passed
```

## Evals run

```text
None: plumbing.
```

## Docker/build/smoke checks

```text
Live, before this PR (main with #4237), from keepup.log and the run logs:
23:15 PR #4263: claude -p --settings ... --resume b37c2084 --fork-session ... -> KEEPUP_DONE, no "starting fresh" line (the fork worked).
22:10 PR #4020 (before #4237 reached main): --resume c3d98538 -> "Failed to resume", "starting fresh" -> KEEPUP_DONE.
Deny rule, live 23:44Z, a headless run with this command line asked to run docker ps:
"Permission denied for Bash: Permission to use Bash with command rtk docker ps --format {{.Names}} has been denied."
```

## Review findings fixed

- Finding: a failed `gh pr comment` was logged as success, and the pause marker was still written.
  - Fix: a shared `_pr_comment` reads gh's exit code, logs `*_failed` with gh's words, and releases the marker so the next limited run tries again.
  - Evidence: `test_a_failed_pause_comment_is_logged_and_tried_again` and `test_gave_up_comment_failure_is_logged`.
- Finding: two runs on different PRs hitting the limit together could both post.
  - Fix: the marker is claimed atomically (`O_CREAT|O_EXCL`) before posting.
- Finding: a guessed 1-hour reset gives each run a new marker name.
  - Fix: the marker is keyed on the pause already in force.
  - Evidence: `test_a_guessed_reset_time_does_not_post_again`.
- Finding: the origin was taken from intent, not from the real command.
  - Fix: `origin = "fork" if "--resume" in cmd`.

## Restart required

```text
No restart required. Cron runs main's script; a git pull on main applies it.
```

## Risks / concerns

- Severity: low. Concern: a weekly limit prints no reset time, so the pause falls back to 1 hour. Mitigation: keep-up retries once an hour, and the limited try fails in seconds and is given back.
- Issues opened: none. Issues closed: none.

## PR link

(below)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
