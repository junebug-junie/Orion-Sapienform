# fix(tooling): eight bugs in the scripts agents and pull requests depend on

## Why this exists

Several of the scripts that coding agents and pull requests run through could fail and say nothing. On 2026-12-16 one empty stray file made a pull deploy 0 of 22 services, and it looked like a normal deploy. The same silence let a migration stay unapplied, a pull request lose its field note, and Orion review a pull request with 43 files missing from the list.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for the eight tickets. They are separate bugs in one area, picked from the open bug list as a group. The PR field notes and the session threads each have a design spec (`2026-11-04-pr-field-notes-design.md`, `2026-11-15-session-threads-design.md`), and this follows both.

## What came before

- PR #3846 stopped a GPU outage from blocking a note run forever. Reading the code after that outage found the three field-note bugs fixed here.
- PR #4254 made the `gh` shim refuse writes in read-only turns. Its code review found the `-h` hole fixed here.
- PR #4406 taught another checker to read the compose tags that still crashed this one.
- PR #5316 was the 143-file pull request whose review packet left files out.
- PR #5581 added a migration with no deploy gate behind it. Orion's review of it found that one refused migration is not reported.

## Related tickets

- A checker that compares a service's settings with its compose file crashed on orion-cortex-exec: issue #4405.
- A coding agent's GitHub write could run under Juniper's own login when a flag's value was `-h`: issue #4247.
- A merged pull request whose two note runs both failed was dropped with no word: issue #3843.
- A long queue pushed merged pull requests out of the 72-hour window with no word: issue #3844.
- One paused note run held up every later note for good: issue #3845.
- Orion's review packet listed only the first 100 files and did not say it was cut: issue #5322.
- One stray file made a pull restart nothing, and the log kept no reason: issue #5256.
- One refused database migration was not reported when a session starts: issue #5630.

## What this changes

- A pull into a checkout that is not clean stops once, names the files, and prints the command that finishes it.
- The next coding session is told when a pull rebuilt nothing, and when a migration did not land.
- The run log says why a service was refused.
- Orion's review packet names every changed file, or says how many are missing.
- PR field notes say which pull requests will never get a note, and a paused run no longer blocks the others.
- An agent can no longer get past the "agents never merge" hook with `--subject -h`.

## What this does not do

- A stray untracked file still blocks a deploy. The ticket calls changing that a separate choice.
- It does not write the field notes that were already lost.
- It does not apply any migration. It only reports.
- Nothing here has been shown on the running system. The deploy path was tested with fakes only.

## Summary

- `rebuild_services_from_git_diff.sh` asks "is this checkout clean?" once, before migrations and services.
- `safe_docker_build.sh` writes the refusal reason to `ORION_REFUSAL_FILE`; the reason goes on the `END` line.
- `check_rebuild_log.py` reports a run that rebuilt 0 services, and each migration that did not land until the live check reads it as applied.
- `gh_shim.sh` (v9) and `pr_draft_gate.py` do not read `-h` as help right after a flag with no `=`.
- `pr_field_note_poll.py` reports `gave_up` and `paused`, looks past the lookback on every tick, and leaves paused runs out of the in-flight count.
- `pr_info` reads the full file list from the REST API when `gh pr view` cut it.

Fixes #4405
Fixes #4247
Fixes #3843
Fixes #3844
Fixes #3845
Fixes #5322
Fixes #5256
Fixes #5630

## Outcome moved

Eight silent failures now leave a line that a person or a session reads. Live evidence that one was real: run rows show PR #4897 with two failed note runs, the last on 2026-12-10, and no report.

## Current architecture

- A pull runs `rebuild_services_from_git_diff.sh`, which applies safe migrations and then calls `safe_docker_build.sh` per service. That wrapper refused a dirty checkout each time, and only the exit code was logged.
- `check_rebuild_log.py` runs at session start. It reported dead runs and steps that failed twice.
- orion-durable-runs polls GitHub every 15 minutes and starts one note run at a time.

## Architecture touched

Coding-agent scripts and hooks, the post-pull deploy scripts, the PR field-note poll in orion-durable-runs, and the shared review-message builder `orion/session_threads/pr_message.py` that Hub also uses.

## Files changed

- `scripts/check_service_env_compose_parity.py`: reads `!override` and `!reset`
- `scripts/gh_shim.sh`, `scripts/hooks/pr_draft_gate.py`: the `-h` rule
- `services/orion-durable-runs/app/pr_field_note_poll.py`, its README: the three field-note fixes
- `scripts/orion_session_thread_lib.py`, `orion/session_threads/pr_message.py`: the full file list
- `scripts/rebuild_services_from_git_diff.sh`, `scripts/safe_docker_build.sh`, `scripts/check_rebuild_log.py`: the deploy path
- Tests beside each. `test_rebuild_deployed_head_catchup.py` overwrote a tracked script, so it ran in a dirty checkout that the real wrapper would refuse; it now hides that edit from git.

## Schema / bus / API changes

- Added: `gave_up` and `paused` in `/health` -> `field_note_poll` and in the tick log
- Removed: none
- Renamed: none
- Behavior changed: `gap_warning` can now appear while newer runs exist. The poll makes one more GitHub search per tick.
- Compatibility notes: `END` lines in `~/.orion/post_pull_rebuild.log` may end in ` reason=...`. New line: `REFUSED reason=dirty_main services=... migrations=N files=... finish=<command>`. The one other reader of `END` lines (`gpu_pool_event_gaps.py`) still matches.

## Env/config changes

- Added keys: none in any service `.env`. `ORION_REFUSAL_FILE` is set by one script for another.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

Each ticket and each review finding with code has a test that was seen to fail with the old code put back, and passes now. The gap warning's added wording was not tried that way. A few guard tests pass on both: plain `--help` still needs no token, and a stray file with nothing to deploy stops nothing.

```text
After the second review: deploy_permission_gate, orion_session_thread_hooks              310 passed
                         services/orion-hub, the same session tests                    281 passed, 89 skipped
check_rebuild_log.py --session-start with one refused migration in a test log: 0.7 s; with a live check that hangs: 6.2 s,
and the report still prints (the hook allows 10 s).

After Orion's first review, with origin/main of 2026-12-23 05:34Z merged:
root: deploy_permission_gate, orion_session_thread_hooks, check_rebuild_log, sql_migration_drift_gate,
      rebuild_services_from_git_diff      518 passed, 1 failed (it pinned a text this change rewords; fixed, passes below)
root: check_rebuild_log, deploy_permission_gate, rebuild_deployed_head_catchup, gh_shim,
      check_service_env_compose_parity, agents_wiki, no_personal_terms                  373 passed
services/orion-durable-runs: test_pr_field_note_poll, test_pr_field_note_graph            44 passed
services/orion-hub: session_threads_core, session_pr_backfill, session_roundup*           281 passed, 89 skipped

After merging origin/main (eddac351c):
root: check_rebuild_log, rebuild_services_from_git_diff, rebuild_deployed_head_catchup, orion_session_thread_hooks,
      gh_shim, check_service_env_compose_parity, agents_wiki, no_personal_terms        417 passed
services/orion-durable-runs: test_pr_field_note_poll, test_pr_field_note_graph            44 passed
services/orion-hub: session_threads_core, session_pr_backfill, session_roundup*           281 passed, 89 skipped (async plugin off)

Before that merge:
services/orion-durable-runs/tests (all; before the review fixes)                          1559 passed, 294 skipped
root: safe_docker_build*, deploy_permission_gate, post_pull_apply_migrations, deploy_migration_gate,
      sync_local_env and 10 more (before the review fixes)                                595 passed
python3 scripts/check_service_env_compose_parity.py orion-cortex-exec                     verdict, exit 0 (crashed before)
```

## Evals run

```text
None. These are deterministic scripts; no eval covers them.
```

## Docker/build/smoke checks

```text
No image was built and nothing was deployed.
scripts/check_rebuild_log.py --session-start against the real logs and database (read-only): prints nothing, about 0.7 s
(the hook allows 10 s). Its live check reads the migrations the log calls refused or failed as applied.
```

## Review findings fixed

The code-review skill ran in a subagent.

- Finding: `gh pr merge 5 --subject -h` also passed the hook that stops agents from merging. It was there before this branch.
  - Fix: the same rule in `pr_draft_gate.py`.
  - Evidence: `test_merge_help_is_not_refused`
- Finding: a migration cut off while it waited for a backup was not reported.
  - Fix: any newest log line except `APPLIED` is checked against the live database.
  - Evidence: `test_a_migration_cut_off_while_it_waited_for_a_backup_is_reported`
- Finding: "migration not tried" cleared after a run that could not reach the database.
  - Fix: only a run that judged the files clears it.
  - Evidence: `test_the_report_keeps_what_is_still_not_rebuilt_and_ends_when_all_are`
- Finding: a service rebuilt in an aborted run was still called not rebuilt.
  - Fix: each successful `up` clears its service.
  - Evidence: the same test
- Finding: the printed recovery command could rebuild the wrong services.
  - Fix: the log line carries the exact command.
  - Evidence: `test_a_stopped_services_run_prints_the_command_that_finishes_it`
- Finding: the gap warning's command starts one run at a time and did not say so.
  - Fix: the warning says to repeat it.
  - Evidence: `test_a_busy_backlog_that_pushes_a_pr_out_of_the_lookback_is_reported`
- Finding: the packet still gave a wrong file count when the REST call failed, and a long list crowded out the diff.
  - Fix: unlisted files count everywhere; the list stops at 10,000 characters and says how many are left.
  - Evidence: `test_a_file_list_that_stays_short_says_how_many_are_missing`, `test_a_very_long_file_list_leaves_room_for_the_diff`
- Finding: some quoted `!override` text crashed the parity check.
  - Fix: the text is read as text.
  - Evidence: `test_compose_merge_tags_are_read_not_a_crash`
- Finding (second review, by hand in a subagent): `docker compose run -d hub cmd --dry-run` started a container without asking. Older than this branch.
  - Fix: after `run`, only words before the service name count, and never a flag's value. `git pull --ff-only --dry-run` is allowed again.
  - Evidence: six more refused and five more allowed cases in `test_deploy_permission_gate.py`
- Finding (same review): missing files were not mentioned when every named file was a design spec.
  - Fix: they are now, and the text says "missing from GitHub's list".
  - Evidence: `test_missing_files_are_said_when_every_named_file_is_a_spec`
- Finding (Orion's review, question 8): `git merge -m -h <branch>` passed the deploy permission check. So did `--base -h` on the rebuild script and `docker compose --profile --dry-run up`.
  - Fix: the same "right after a flag" rule in `deploy_permission_gate.py`.
  - Evidence: six new cases in `test_deploy_permission_gate.py`; all six fail on the old code.
- Finding (question 6): files GitHub's list left out were counted as code, design specs included.
  - Fix: they are named beside the count, not in it.
  - Evidence: `test_a_file_list_that_stays_short_says_how_many_are_missing`
- Finding (questions 3 and 5): the session report was tested on hand-written lines only.
  - Fix: it now also reads lines the real scripts write, and the real `--json` output of the migration check.
  - Evidence: `test_the_session_report_reads_the_lines_the_real_scripts_write`, `test_the_session_start_report_reads_the_real_json_output`
- Not changed: Hub's own backfill reads at most 300 files. No recent pull request is near that.

## Restart required

Rebuild after merge: `orion-durable-runs`, `orion-hub`, `orion-harness-governor` (named by `rebuild_affected_services.py` for this branch). Restarting Hub or the governor cuts any chat reply or agent turn in flight. A `git pull` on the primary checkout does all of it and installs the new `gh` shim. It needs Juniper's yes.

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only
```

## Risks / concerns

- Severity: low
- Concern: help after a flag with no value (`gh pr merge 5 --squash --help`) now counts as a write: it needs a bot token, and the merge hook refuses it.
- Mitigation: put `--help` right after the command.
- Severity: low
- Concern: a service rebuilt by hand with `safe_docker_build.sh` leaves no line in the run log, so the "rebuilt 0 services" report can stay for up to 72 hours.
- Mitigation: the report says "No later run in the log rebuilt", and it ages out.
- Severity: low
- Concern: one migration step that could not reach the database (`exit_2`) still needs two in a row before session start reports it, unless a stopped pull came before it.
- Mitigation: the deploy gate still refuses the services that need the migration.
- Severity: low
- Concern: the session-start reports reach someone only when a coding session starts. Nothing pushes them.
- Mitigation: whoever runs the pull sees the stop in their terminal.
- Severity: low
- Concern: a git dry run right after a flag the deploy check does not know now needs Juniper's yes.
- Mitigation: the common flags are listed; otherwise put `--dry-run` first.
- `.agents/wiki/deployments.md` does not describe the new stop or reports yet. Another branch is changing the wiki, so it was left alone.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5762
