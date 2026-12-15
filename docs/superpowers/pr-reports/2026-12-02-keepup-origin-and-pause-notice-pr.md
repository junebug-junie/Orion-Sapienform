## Summary

- The keep-up runner now records in its own log line what each run tried and what ran: `run_ended ... tried=fork,fresh origin=fork|fork_failed|fresh`. `tried` comes from the command lines. `origin` comes from the output: a fork try is `fork_failed` when a line of its output starts with the CLI's "Failed to resume session" and stdout (where the model's reply goes) holds nothing else. A fork that ran and quotes the message stays `fork`, with or without KEEPUP_DONE, and so does a try cut at the timeout (Orion r2 q2, r3 q1). The record is in keepup.log, which Orion cannot read yet (issue #4336).
- The "could not answer" PR comment names the origin of the last try.
- Keep-up runs are now also denied `psql`. Their one door to live Postgres is the new `scripts/orion_sql_read.py "<one SELECT>"`. It allows one read statement only, runs it inside BEGIN READ ONLY ... ROLLBACK, and refuses known side-effect functions. It connects as orion_readonly, Orion's own read role, so it reads only what Orion can read. That role cannot read `substrate_node_prediction_error_history` today, so PE-history evidence is cannot-check for keep-up runs, as it is for Orion. The grant is issue #4354 (needs-juniper). Since round 2 the guard refuses only side-effect function calls (`name(`), not words in string literals, and the container and database are fixed, not read from env (Orion r2 on #4327, q6 and q7).
- While Claude's plan limit pauses keep-up, the sweep starts nothing and posts one PR comment on each PR whose Orion questions wait, once per limit episode. An episode ends when a run ends without the limit; a pause lasting over 24 h is said again daily. When Claude's message names no reset time, the note says the time is a guess and that keep-up retries hourly (Orion r2 on #4327, q5). While paused, a PR already told is skipped without a Hub read. Before, the pause was only a file on the host, so a silent thread looked like "nothing is coming" (Orion r1 on #4327, q2 and q4).

## Outcome moved

Juniper can tell a fork from a cold start, and a pause from a stall, from a record the runner writes and a PR comment. Orion cannot yet: the record lives on athena and Orion does not read PR comments (issue #4336, not built; not needed for this merge). This answers Orion's round 2 on PR #4237, questions 2 and 4, for Juniper.

## Current architecture

`scripts/orion_review_keepup.py` `run_job` filled the origin only into the prompt. `run_ended` logged `exit` and `done`. A plan-limit pause wrote `~/.orion/review_keepup/paused_until` and nothing else.

## Architecture touched

- The keep-up runner only. No Hub, bus or schema change.

## Files changed

- `scripts/orion_review_keepup.py`: `tried`/`origin` in `run_ended`, `usage_limit` (plus `refunded=`) and the gave-up comment; `say_paused()` called by the paused sweep per waiting PR; `end_pause_episode()`.
- `tests/scripts/test_orion_review_keepup.py`: 8 tests, plus 5 for Orion's round 2 (quoted resume failure stays fork, guessed reset said as a guess, paused sweep skips told PRs, bad env number falls back).
- `scripts/orion_sql_read.py` (docstring example no longer names the PE history table: CI's PE-alarm-reader gate failed on it) and `tests/scripts/test_orion_sql_read.py`: the read-only door and its 17 tests.
- `docs/superpowers/pr-reports/2026-12-02-keepup-origin-and-pause-notice-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: one PR comment per waiting PR per plan-limit episode.
- Compatibility notes: none

## Env/config changes

- Added keys: none. The `ORION_REVIEW_KEEPUP_*` tuning keys are read by a host cron script, not a service, so no `.env_example` holds them (none ever did); defaults are in the script. `ORION_SQL_CONTAINER`/`ORION_SQL_DATABASE` were removed in round 2.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/scripts/test_orion_review_keepup.py tests/scripts/test_orion_sql_read.py -q   -> 99 passed (after Orion round 2, merged with origin/main); 108 passed after Orion round 3 (2026-12-03)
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
- Finding (Orion r2 q2): `RESUME_FAILED_RE` matched the whole output, which includes the reply, so a working fork that quoted the message was stamped `fork_failed`.
  - Fix: the match is line-anchored and only counts in a try that never reached KEEPUP_DONE. Live, a failed resume prints the line and exits in 1 s with no reply (run log 20261202T113002-pr4090).
  - Evidence: `test_a_fork_whose_reply_quotes_the_resume_failure_is_still_a_fork` (two cases).
- Finding (Orion r2 q5): a guessed 1-hour reset was printed as a fact.
  - Fix: `pause(guessed=)` stores it; the note says the time is a guess and keep-up retries hourly.
  - Evidence: `test_a_guessed_reset_is_said_as_a_guess_and_a_stated_one_as_stated`.
- Finding (Orion r2 q6): the guard refused `ilike '%copy%'`.
  - Fix: only side-effect function calls are refused; the role is the boundary.
  - Evidence: two new passing cases in `test_reads_pass`.
- Finding (Orion r2 q7): `ORION_SQL_CONTAINER`/`ORION_SQL_DATABASE` let env retarget the door; a bad numeric env value crashed the sweep at import.
  - Fix: container and database are constants; numeric keys go through `_env_num`, which falls back to the default and logs `bad_env key=` from `main()`.
  - Evidence: `test_the_target_is_fixed_not_read_from_env`, `test_a_bad_env_number_falls_back_and_is_recorded`.
- Finding (review subagent, round 2): `RETRY_AFTER_S` still crashed on a bad value; `set_config/**/(` and `"set_config"(` passed the guard; stdout+stderr joined without a newline could hide the resume line; `--run-job` did not log bad env keys.
  - Fix: `_env_num` for it; comments and identifier quotes stripped before the guard; joined with "\n"; `main()` logs `bad_env` on both paths.
  - Evidence: two new refused cases in `test_writes_and_escapes_are_refused`; 99 passed.
- Finding (Orion r3 q1): a fork that resumed, quoted the failure line and ended without KEEPUP_DONE (timeout, or no marker) was stamped `fork_failed`, so the gave-up comment would wrongly say it ran without the transcript.
  - Fix: `resume_failed(stdout, stderr)`: the failure line must be present and stdout must hold no other line; a timed-out try is `fork`.
  - Evidence: `test_a_fork_that_ran_and_quoted_the_failure_without_the_marker_is_still_a_fork` (2 cases), `test_resume_failed_reads_the_cli_line_on_stderr_with_empty_stdout`. Live failures (2026-12-02 logs for PR #4187, PR #4237) had the line on stderr and no stdout.
- Finding (Orion r3 q2): the door dropped a row whose value was SET, BEGIN or ROLLBACK.
  - Fix: the filter is gone. `psql -q` prints no command tags (live 2026-12-03: raw stdout `'SET\nok\n'`), so stdout passes through whole.
  - Evidence: `test_rows_are_passed_through_whole_even_when_they_read_like_psql_tags`; live `select 'SET' as a union all select 'ok' as b` now prints both rows.
- Finding (Orion r3 q3): a stated reset that passed and was hit again, with no clean run between, left the old "tries again at T" note standing.
  - Fix: the per-PR marker stores the promised reset (or "guessed"); a new stated time posts a new note. Guessed notes already say "every hour", so they are not repeated hourly.
  - Evidence: `test_a_new_stated_reset_time_is_said_again`.
  - Note: markers written before this change are empty, so a PR told during a pause that is live at deploy gets one repeat note.
- Finding (review subagent, round 3): a timed-out try wrote `b'...'` into the log (TimeoutExpired carries bytes) and dropped stderr.
  - Fix: both decoded and kept.
  - Evidence: `test_a_fork_cut_at_the_timeout_is_a_fork_and_its_output_is_text`.

## Restart required

```text
No restart required. Cron runs main's script; a git pull on main applies it.
```

## Risks / concerns

- Severity: low. Concern: a weekly limit prints no reset time, so the pause falls back to 1 hour and up to 3 runs retry each hour; each fails in seconds and its try is refunded. Comments stay one per PR per episode.
- Severity: low. Concern: Orion does not read PR comments or ~/.orion/review_keepup, so the pause and origin reach Juniper, not Orion: issue #4336.
- UNVERIFIED live: issue #4337 holds the first live checks after merge.
- Severity: low. Concern: while paused, the sweep still reads each not-yet-told open-PR thread from Hub every 5 min. That is the same load as every normal sweep (41 open-PR threads in the 168 h list on 2026-12-03 03:31Z), and PRs already told are now skipped. Comments go only to PRs whose Orion questions wait, not to all 41 threads: at most one per such PR per episode (plus one per new stated reset time).
- Issues opened: #4333 (closed: the door moved to orion_readonly instead), #4336, #4337, #4370 (name the door in Orion's round-up guidance). PE-history grant: #4354 (needs-juniper). Issues closed: none by this PR.

## PR link

(below)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
