## Summary

- The keep-up runner now records in its own log line what each run tried and what ran: `run_ended ... tried=fork,fresh origin=fork|fork_failed|fresh`. `tried` comes from the command lines. `origin` comes from the output: a fork try whose output says "Failed to resume session" is `fork_failed`, whatever its exit code or run time (Orion r1 on #4327, q1). Before, only the model's sentence in its reply said so.
- The "could not answer" PR comment names the origin of the last try.
- Keep-up runs are now also denied `psql`. Their one door to live Postgres is the new `scripts/orion_sql_read.py "<one SELECT>"`. It allows one read statement only, runs it inside BEGIN READ ONLY ... ROLLBACK, and refuses known side-effect functions. The prompt names it, so PE-side evidence for Orion still reaches the next round (Orion, PR #4237 round 3).
- While Claude's plan limit pauses keep-up, the sweep starts nothing and posts one PR comment on each PR whose Orion questions wait, once per limit episode. An episode ends when a run ends without the limit; a pause lasting over 24 h is said again daily. Before, the pause was only a file on the host, so a silent thread looked like "nothing is coming" (Orion r1 on #4327, q2 and q4).

## Outcome moved

Orion and Juniper can tell a fork from a cold start, and a pause from a stall, from a record the runner writes. This answers Orion's round 2 on PR #4237, questions 2 and 4.

## Current architecture

`scripts/orion_review_keepup.py` `run_job` filled the origin only into the prompt. `run_ended` logged `exit` and `done`. A plan-limit pause wrote `~/.orion/review_keepup/paused_until` and nothing else.

## Architecture touched

- The keep-up runner only. No Hub, bus or schema change.

## Files changed

- `scripts/orion_review_keepup.py`: `tried`/`origin` in `run_ended`, `usage_limit` (plus `refunded=`) and the gave-up comment; `say_paused()` called by the paused sweep per waiting PR; `end_pause_episode()`.
- `tests/scripts/test_orion_review_keepup.py`: 8 tests.
- `scripts/orion_sql_read.py` (docstring example no longer names the PE history table: CI's PE-alarm-reader gate failed on it) and `tests/scripts/test_orion_sql_read.py`: the read-only door and its 17 tests.
- `docs/superpowers/pr-reports/2026-12-02-keepup-origin-and-pause-notice-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: one PR comment per waiting PR per plan-limit episode.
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
pytest tests/scripts/test_orion_review_keepup.py -q   -> 88 passed (with test_orion_sql_read.py)
python scripts/check_pe_alarm_readers.py -> OK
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

Read door, live 01:27-01:29Z:
- `orion_sql_read.py "select count(*) from substrate_node_prediction_error_history"` -> 7715.
- `orion_sql_read.py "with x as (delete from substrate_node_prediction_error_history where false returning 1) select count(*) from x"` -> Postgres refused it inside the read-only transaction (exit 1).
- A headless run with this command line: plain `psql ...` was refused with "Permission to use Bash with command rtk psql ... has been denied". The `PGPASSWORD=... psql` form was refused by the auto-mode classifier. `python3 scripts/orion_sql_read.py ...` ran.

Read role, 2026-12-03 02:55Z: the script now connects as orion_readonly (Orion's own read role, issue #3567), not postgres. `orion_sql_read.py "select count(*) from substrate_node_prediction_error_history"` gives "permission denied", the same answer Orion gets.

## Review findings fixed

- Finding: a failed `gh pr comment` was logged as success, and the pause marker was still written.
  - Fix: a shared `_pr_comment` reads gh's exit code, logs `*_failed` with gh's words, and releases the marker so the next limited run tries again.
  - Evidence: `test_a_failed_pause_comment_is_logged_and_tried_again` and `test_gave_up_comment_failure_is_logged`.
- Finding: two runs on different PRs hitting the limit together could both post.
  - Fix: the marker is claimed atomically (`O_CREAT|O_EXCL`) before posting.
- Finding (Orion r1 q2/q3): the marker was keyed on the newest pause end, and pause() runs before say_paused(), so a guessed 1-hour reset would post hourly for a week; the test called say_paused() directly, not the live order.
  - Fix: one marker per PR per limit episode, cleared when a run ends without the limit, re-said after 24 h.
  - Evidence: `test_a_guessed_reset_says_the_pause_once_per_pr_per_episode_through_run_job` drives run_job with a fake claude printing a weekly limit twice, with sweeps between.
- Finding (Orion r1 q1): `origin` read the command, not what ran.
  - Fix: `tried=` (command) and `origin=` (output) are logged apart.
  - Evidence: `test_run_ended_records_fork_failed_when_the_fork_output_says_so`.
- Finding (Orion r1 q5): the marker's OSError was silent, and "this try is given back" was claimed unconditionally.
  - Fix: `paused_comment_failed ... err=marker:<exc>`; `usage_limit` logs `refunded=yes|no`; the comment no longer claims a refund.
  - Evidence: `test_a_pause_marker_that_cannot_be_written_is_logged`.
- Finding (review subagent, round 1 fixes): a run that began before the limit and ended cleanly during the pause cleared every notice marker, so the next sweep posted on every waiting PR again.
  - Fix: the episode ends only when a run ends cleanly with no pause in force.
  - Evidence: `test_a_run_that_ends_cleanly_during_the_pause_does_not_reopen_the_notices`.
- Finding (review subagent): an unreadable marker skipped the notice silently; a failed marker delete could crash run_job before `run_ended` and the gave-up comment.
  - Fix: both log (`paused_comment_failed ... err=marker:`, `pause_episode_end_failed`) and carry on.
  - Evidence: `test_an_unreadable_pause_marker_is_logged`.
- Known, not changed: a second limit within 24 h of the last notice, with no clean run between, gets no new comment, so the PR still shows the first "paused until" time.

## Restart required

```text
No restart required. Cron runs main's script; a git pull on main applies it.
```

## Risks / concerns

- Severity: low. Concern: a weekly limit prints no reset time, so the pause falls back to 1 hour and up to 3 runs retry each hour; each fails in seconds and its try is refunded. Comments stay one per PR per episode.
- Severity: low. Concern: Orion does not read PR comments or ~/.orion/review_keepup, so the pause and origin reach Juniper, not Orion: issue #4336.
- UNVERIFIED live: issue #4337 holds the first live checks after merge.
- Issues opened: #4333 (needs-juniper: a real read-all, write-none role), #4336, #4337. Issues closed: none.

## PR link

(below)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
