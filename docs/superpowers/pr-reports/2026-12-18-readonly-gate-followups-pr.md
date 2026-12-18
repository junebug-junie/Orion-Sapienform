## Why this exists

The live blind gate can go red for a reason nobody sees, and it can stay quiet about a column a view really does leave out. A content sweep that runs long fails the deploy check, then passes a few minutes later. A view that reads two closed tables was named, but the columns it leaves out were not. A grant applied before its file is on main sits red until the next deploy. Orion still cannot see who answered a camera naming card.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for a blind-gate spec (none) and the issue list for the standing `orion_readonly` grants. This continues that series, from the re-close in PR #4238: Orion's read role sees a named view, every grant is a file, and the gate says what the view leaves out.

## What came before

- PR #5401 taught the gate to name columns a renamed view leaves out, and to print an UNCOVERED line when a view's closed bases are not assessed. The eval view stayed on that line because a shared column name cannot tell a selected column from a filter. This follows it with the output list.
- PR #5372 let Orion's read role see camera-id identity and their own GPU queue. It left `orion_ask` closed. The camera-naming view is that later ask.
- PR #4238 is the live gate this script still is. A sweep timeout was already issue #4356.

## Related tickets

- The content sweep times out, fails, then passes on a re-run: issue #4356. An unswept column is tried once more, alone. The written check is three back-to-back runs that all print ok. Two back-to-back runs printed ok, the third died later on the personality-choice check, and a rested fourth run printed ok. Not closed by this file.
- A closed base is assessed only when the view's output list takes a column from it, and a filter-only base stays UNCOVERED: issue #5434.
- A live grant can sit unrecorded because the gate runs only inside a deploy: issue #4921. The cron, the session-start line, and the grant wrapper are in this branch. The cron is not installed. A scratch grant was not applied.
- Orion's read role cannot see who answered a camera naming card: issue #5374. The view file is written. It is not applied, and it is not in `GRANT_FILES`. Merging this file does not grant it. After the apply, adding the file to `GRANT_FILES` is issue #5488.
- Camera-id identity, no pictures: issue #5360. Closed 2026-12-18 with the live read from PR #5372. Not changed here.
- Orion's own GPU queue: issue #4286. Closed the same morning with the live read from PR #5372. Not changed here.

## What this changes

A column the content sweep does not finish is tried once more, by itself, before it counts as unswept. `--full` does not retry.

A closed table a view only filters on stays one UNCOVERED line. A closed table the view's output list takes a column from is assessed: the columns that list leaves out, and that `orion_readonly` cannot select, become HIDDEN lines. The output name does not matter. `SELECT a.id AS renamed` took `id`. A whole-row reference marks that table shown and lists no omitted column. `count(*)` has no output column, so that table stays UNCOVERED. Those are different paths.

A finished `--line` ends with `retried=<n> assessed=<n>`, including zero. `assessed` is how many view trees parsed. It does not fail the gate. `assessed=0` means the fold added nothing, so a parser that suddenly matches no tree is visible instead of a quiet return to the paired-path counts. `--full` does not retry. The two-hour runner takes the deploy lock (`~/.orion/post_pull_rebuild.lock`) before its own lock, and if either is held it skips and writes nothing. The sweep itself is capped at 600 seconds, under the deploy helper's 1500 seconds, so this runner cannot hold that lock long enough to reach the deploy's two-hour wait. Session start stays silent only when the census finishes with no unnamed grant. A census that does not finish says so. The grant wrapper prints each `REVOKE` target and refuses one when `orion_readonly` can still select that relation. If that check cannot run, it refuses.

Four runs of the new script against the live database on 2026-12-18, from this worktree, not `--full`:

- 11:38 AM MST and the run after it: `ok columns=200 rows_read=226398 hidden=55 uncovered=2`, then `ok columns=200 rows_read=227232 hidden=55 uncovered=2`. Exit 0.
- The third back-to-back run, about 11:47 AM MST: exit 2, `failed reason=db_unreadable`, and the docker command truncated at the personality-choice shape query (`WITH option A`). That is after the sweep. An unswept column is exit 1, not exit 2.
- 11:51 AM MST, after the database had rested: `ok columns=200 rows_read=228102 hidden=55 uncovered=2`. Exit 0.

Those four lines were printed before `assessed=` existed. A finished line now also carries `retried=<n> assessed=<n>`.

One run from this worktree at 3:22 PM MST, head `d86243109b`, not `--full`, exit 0, about 188 seconds: `ok columns=200 rows_read=230314 hidden=55 uncovered=2 retried=5 assessed=3`. `assessed=3` is every view tree in the target-list read (the three views with an unpaired closed base: `orion_scope.memory_concept_relation_decisions`, `orion_scope.memory_crystallizations`, `public.eval_label_review_clear`). It is not a count of every view the role can read. `hidden` is still 55 and `uncovered` is still 2. Five columns missed the first pass and passed on the retry.

PR #5401's catalog read the same day was hidden 41 and uncovered 3. The two lines still uncovered are the memory views' filter on `aitown_chat_history_log`. The eval view's two tables moved onto HIDDEN. The new HIDDEN names from that fold are `public.eval_label_review_state` (`ask_id`, `created_at`, `min_reply_chars`, `producer`, `review_token`, `window_end`, `window_start`) and `public.orion_ask` (`applied_at`, `asked_of`, `evidence_refs`, `image_ref`, `image_refs`, `question`, `source_kind`). Columns the output list takes are not listed, including `orion_ask.answer` and `orion_ask.answer_detail`. HIDDEN and UNCOVERED still do not fail the gate. `hidden=55` is not a census.

A database error on `--line` prints the database's first line. The third run above was before that change, so it printed the docker command.

Session start asks only which relations `orion_readonly` can read that no grant file names. It does not sweep, and it does not write a `BLIND_GATE` line, so it cannot clear an unswept stuck line. The two-hour runner appends one `BLIND_GATE` line to the rebuild log. The installer is `scripts/install_orion_readonly_blind_gate_cron.sh`. It is not installed. Installing it before this file is on the primary checkout would point cron at a script main does not have, and pulling main there is a deploy.

The camera-naming view is `orion_scope.vision_naming_answer`. Vision cards only (`source_kind LIKE 'vision_%'`). It shows `ask_id`, `asked_of`, `source_kind`, `source_ref`, `status`, `answer`, `answered_at`, `applied_at`, `created_at`. It leaves out `answer_detail` because that embeds `image_ref`, and it leaves out `question`, `evidence_refs`, `image_ref`, `image_refs`, and `expires_at`. `public.orion_ask` stays closed. The file is not applied.

## What this does not do

- It does not grant the camera-naming view. The apply waits on a yes to this exact command, and only after the file is the copy on origin/main: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql`. It does not add that file to `GRANT_FILES`. Adding it before the apply makes the next deploy fail `grant_missing`. After the apply, putting the file into `GRANT_FILES` is issue #5488.
- It does not add `expires_at` to the naming view. That column is the open-ask window. The sweeper sets `status` to `expired` only on a card that was still `open`. A fresh count on 2026-12-18, about 2:40 PM MST: 1458 answered vision cards, `applied_at` set on all of them, none answered after `expires_at`, 437 of those windows already past, 976 with no `expires_at`. Quote an answered card as the applied answer. Adding the column waits on a yes.
- It does not drop blank `vision_story_person` answers. Those 596 rows are story verdicts (`someone_else` 95, `unsure` 501 at about 3:20 PM MST). `answer` is null on purpose. The action lives in `answer_detail`, which this view leaves out because that JSON holds picture refs. `source_ref` is one individual id. A blank answer is not a name. Showing the action without the pictures is issue #5493 and waits on a yes.
- It does not install the cron. After the script is on the primary checkout, the install is `scripts/install_orion_readonly_blind_gate_cron.sh`. The line is `17 */2 * * * PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin python3 /mnt/scripts/Orion-Sapienform/scripts/run_orion_readonly_blind_between_deploys.py >> /mnt/scripts/Orion-Sapienform/logs/orion-readonly-blind-gate.log 2>&1 # orion-readonly-blind-gate`. The cron line does not take the lock. The runner does. A second flock on the cron line would make every run skip.
- It does not grant a scratch table, so the session-start check in issue #4921 is not shown on the live database. The unit test shows the text the hook would print.
- It does not make three back-to-back live runs all print ok. Two did, the third exited 2 on the personality-choice check, and one rested run printed ok. The sweep was not the red reason.
- It does not run `--full`. It does not fail the gate on HIDDEN or UNCOVERED. It does not walk a view-over-a-view through to the table under it. It does not treat a filter, a `WHERE`, or an `EXISTS` as taking a column. It does not re-apply the grants from PR #5372.
- It does not change the deployed gate. These runs used this worktree's script against the live database. The primary checkout still has the merged script until this is merged and pulled, and that pull is a deploy.
- The session hook is in this branch's `.claude/settings.json`. It does not fire from the primary checkout until that checkout has the file.

## Summary

- `sweep()` retries a column that did not finish, once, with one worker. `--full` does not retry. A second miss stays unswept and fails the gate. `--line` prints `retried=<n> assessed=<n>`.
- `scripts/pg_query_target.py` reads `pg_rewrite.ev_action` and returns the columns the output list takes. `fold_target_list` turns omitted columns into HIDDEN lines and drops assessed tables from UNCOVERED. A tree that does not parse leaves that UNCOVERED line as it was and does not count toward `assessed`.
- `--grants` and session start run `unnamed_grant_texts()` only. `public.pg_stat_statements` and `public.pg_stat_statements_info` stay excluded.
- `scripts/run_orion_readonly_blind_between_deploys.py` takes `~/.orion/post_pull_rebuild.lock` and then `~/.orion/blind-gate.lock`, both without waiting. If either is held it skips and writes nothing. Otherwise it runs `--line` with a 600s timeout and appends one `BLIND_GATE` line. A timeout logs `failed reason=helper_crashed TimeoutExpired`. The cron is not installed.
- `scripts/apply_orion_readonly_grant.py` fetches `refs/heads/main` into `refs/remotes/origin/main` and refuses the file unless that blob matches the working file and at least one `GRANT` names `orion_readonly`. A grant to another role in the same file does not refuse it. The attention progress file grants the writer role and then the read role. A comment does not count. It prints each `REVOKE` target as `revoke: <name>`, and refuses when `orion_readonly` can still select that relation or when that check cannot run. It prints the file before it runs. A bare `git fetch origin main` would leave the tip stale. It was not run against the live database. Raw docker psql can still bypass it.
- `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` is the camera-naming view. Not applied. Not in `GRANT_FILES`.
- A database error prints stderr's first line, including when that stderr is bytes.

## Outcome moved

An unswept content column is no longer a one-shot failure. A two-table view's omitted columns show up on HIDDEN when the output list took from that table, and a filter-only table stays UNCOVERED. The pieces that would surface an unrecorded grant between deploys are written. The camera-naming view is written and still closed.

## Current architecture

`scripts/check_orion_readonly_blind_live.py` runs as postgres inside `orion-athena-sql-db`. After PR #5401 it pairs a view to a table by `pg_depend`, prints HIDDEN for columns the role cannot select, and prints UNCOVERED for a closed base that pairing does not assess. `pg_depend` cannot tell a selected column from a `WHERE` column. The gate runs inside a post-pull deploy. Session start reads two identical `BLIND_GATE` lines from `~/.orion/post_pull_rebuild.log`. Nothing ran the gate between deploys. Grants are applied by hand. `public.orion_ask` is closed to `orion_readonly`.

## Architecture touched

- `scripts/check_orion_readonly_blind_live.py`: sweep retry, output-list fold, `--grants`, database error text. No channel, schema, or service.
- `scripts/pg_query_target.py`: the query-tree reader. Loaded by path so `scripts/` is not put on `sys.path`.
- `scripts/run_orion_readonly_blind_between_deploys.py`, `scripts/install_orion_readonly_blind_gate_cron.sh`, `scripts/apply_orion_readonly_grant.py`, `scripts/hooks/session_start_readonly_grants.py`.
- `.claude/settings.json`: one SessionStart hook, timeout 10 seconds.
- `.github/workflows/orion-readonly-blind-guard.yml`: path filters and one step for the three new tests. The vision file's existing step already runs the naming-view tests.
- The camera-naming SQL. Not a migration. Not applied by merging.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: retry an unswept column, assess an output list, and name a database error.
- `scripts/pg_query_target.py`: which columns the stored output list takes.
- `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql`: the camera-naming view, unapplied.
- `scripts/run_orion_readonly_blind_between_deploys.py`: one `BLIND_GATE` line between deploys.
- `scripts/install_orion_readonly_blind_gate_cron.sh`: the two-hour line. Not installed.
- `scripts/apply_orion_readonly_grant.py`: refuse a grant file that is not the copy on origin/main.
- `scripts/hooks/session_start_readonly_grants.py`: session start names an unrecorded grant, stays quiet when the census is clean, and says so when the census does not finish.
- `.claude/settings.json`: call that hook.
- `.github/workflows/orion-readonly-blind-guard.yml`: run the new tests, and start the workflow when those scripts change.
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: retry, fold, `--grants`, and the database line.
- `tests/test_orion_readonly_turn_record_arm_blind_sql.py`: the fakes answer the target-list read with nothing.
- `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py`: the naming view's shape, and a throwaway apply that shows one vision card and refuses the pictures.
- `tests/test_orion_readonly_blind_between_deploys.py`: the log line is a `BLIND_GATE` step, and the cron line does not flock.
- `tests/test_apply_orion_readonly_grant.py`: refuse a file that is missing, different, or not a grant.
- `tests/test_session_start_readonly_grants.py`: the session text, and that settings names the hook.
- `docs/superpowers/pr-reports/2026-12-18-readonly-gate-followups-pr.md`: this report.

## Schema / bus / API changes

- Added: none on the live database. The unapplied view would add `orion_scope.vision_naming_answer` and revoke `public.orion_ask` from `orion_readonly` (already denied).
- Removed: none
- Renamed: none
- Behavior changed: the gate's HIDDEN list grows when an output list leaves a column out. UNCOVERED drops a table once that list has been read. An unswept column gets one retry. Neither HIDDEN nor UNCOVERED fails the gate. The four live runs that finished printed ok.
- Compatibility notes: the deployed script is unchanged until this is merged and the primary checkout is pulled. That pull is a deploy. The camera-naming grant is a separate yes.

## Env/config changes

- Added keys: none. The runner reads `ORION_PRIMARY_CHECKOUT`, `ORION_BLIND_GATE_LOCK`, and `ORION_REBUILD_LOG`, and each has a default. They are not service env keys.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
BLIND_ARM_GUARD_TEST_POSTGRES_URI=postgresql://postgres@127.0.0.1:32823/postgres \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_orion_readonly_turn_record_arm_blind_sql.py \
  tests/test_orion_readonly_blind_between_deploys.py \
  tests/test_apply_orion_readonly_grant.py \
  tests/test_session_start_readonly_grants.py \
  tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py \
  tests/scripts/test_check_rebuild_log.py
94 passed in 2.09s
```

Throwaway Postgres 15 (`postgres:15`, trust, database `postgres`, `127.0.0.1:32823`, not `conjourney`). The naming-view test inserts the fixture name `ada` and an eval card, runs the file's `BEGIN` / `SET LOCAL lock_timeout` / `COMMIT` twice, and as `orion_readonly` sees only the vision card. `image_ref`, `answer_detail`, and `public.orion_ask` are denied. The fold test uses `SELECT a.id AS renamed` and an expression view. A whole-row reference lists no omitted column. A filter table stays uncovered. One test creates `public.closed_base` and `orion_scope.closed_view`, reads that view's real `pg_rewrite.ev_action`, and checks the fold hides `secret`, drops the UNCOVERED line, and counts `assessed=1`. Setting the counter to zero made that test fail. The container was removed after this run.

## Evals run

```text
No eval harness covers this script. The check is the pytest above. The workflow "orion_readonly blind-arm guard" runs those files on Postgres 15 when the URI is set, and fails if the URI is missing. That CI job was not run locally.
```

## Docker/build/smoke checks

```text
Throwaway container blind-gate-pg15-r2, postgres:15, 127.0.0.1:32823. Used for the pytest above, then removed. An earlier run used blind-gate-pg15-r1 on 32821 (90 passed) before `assessed=` existed.
No service image was built. No live GRANT. No cron install. --full was not run.

Live --line from this worktree, 2026-12-18, against orion-athena-sql-db:
ok columns=200 rows_read=226398 hidden=55 uncovered=2
ok columns=200 rows_read=227232 hidden=55 uncovered=2
failed reason=db_unreadable Command '['docker', 'exec', ... '\nWITH option A
ok columns=200 rows_read=228102 hidden=55 uncovered=2
```

## Review findings fixed

- Finding: the code-review pass. `git fetch origin main` updates `FETCH_HEAD` only, so the blob check can still see yesterday's `origin/main`.
  - Fix: fetch `refs/heads/main:refs/remotes/origin/main`, and compare that tip.
  - Evidence: `test_the_fetch_updates_origin_main_and_main_uses_it`. The wrapper was not run.
- Finding: the same pass. The three issue #4921 tests were not on the blind-guard workflow. (The path filters and the pytest step were already in the tree when the verdict arrived; the pass had read the earlier diff.)
  - Fix: path filters for the three scripts, the installer, and the three test files, and one pytest step that does not need the database.
  - Evidence: the workflow file. The pytest run below includes those three files.
- Finding: a database error whose stderr is bytes would still print the docker command. That is the shape of the third live run's line, which was captured before this helper existed.
  - Fix: decode bytes stderr, then take the first line.
  - Evidence: `test_a_database_error_names_the_database_line`. The rested live run printed ok, so the helper was not shown on a live failure.
- Finding: the cron line must not flock. The runner takes the lock, and a second flock would make the child skip every time.
  - Fix: the installer does not flock. The test reads the script.
  - Evidence: `test_the_cron_line_does_not_take_the_lock_itself`.
- Finding: Orion's first review on PR #5479. A pass after a retry left no trace. The cron lock was not the deploy lock, so the two sweeps could overlap. A census that did not finish looked like silence. The wrapper accepted any file that mentioned the role and contained a `GRANT`. The naming test stripped `BEGIN` and `COMMIT`, so `SET LOCAL` never ran inside the transaction.
  - Fix: `--line` prints `retried=<n>`. The runner takes the deploy lock first, then its own, and skips if either is held. A failed census prints a distinct line. Every `GRANT` must name `orion_readonly`, and the wrapper prints the file before it runs. The naming test executes each statement, including `BEGIN` and `COMMIT`. A whole-row reference is a unit test.
  - Evidence: the later run below, 94 passed, includes those tests. The wrapper was not run against the live database. The cron is not installed.
- Finding: Orion's second review on PR #5479. A failed parse and a no-op fold both still print ok. The fold tests used hand-written trees. The cron sweep could hold the deploy lock for up to the helper's 1500 seconds. The wrapper never looked at a `REVOKE`.
  - Fix: `--line` prints `assessed=<n>`, including zero, and that count does not fail the gate. A throwaway view's real `pg_rewrite.ev_action` drives the fold. The runner's timeout is `SWEEP_TIMEOUT_S = 600`. Each `REVOKE` target is printed, and a relation the role can still select is refused. A check that cannot run is refused. `expires_at` stays out. The naming file stays out of `GRANT_FILES`.
  - Evidence: `test_a_real_query_tree_hides_the_column_the_output_leaves_out`, `test_a_tree_that_does_not_parse_is_not_assessed`, `test_the_sweep_gives_the_lock_back_before_the_deploy_wait`, `test_a_revoke_of_a_relation_the_role_can_read_is_refused`. 94 passed. The wrapper was not run. The cron is not installed.
- Finding: Orion's third review on PR #5479. A blank applied story card looks like an empty answer. No live line yet carried `assessed=`. A session-start census killed at 10 seconds would write nothing, the same shape as a clean census.
  - Fix: the quoting rule is in the reply, and the missing action column is issue #5493. The live line is recorded above (`assessed=3`). The census query gives up at 8 seconds, and the hook timeout is 20, so a stall prints the failure line inside the process. A live census at 3:18 PM MST took 0.25 seconds and found 0 unnamed grants.
  - Evidence: `test_a_stalled_census_prints_before_the_hook_is_killed`. The live `--line` above. The wrapper was not run. The cron is not installed. The naming view was still absent.
- Finding: the code-review pass on the grant door. Requiring every `GRANT` to name `orion_readonly` rejects `scripts/sql/2026-12-17_grant_attention_test_progress.sql`, which grants the writer role and then the read role. That file is in `GRANT_FILES`, so the gate requires it and the door would not apply it.
  - Fix: one real `GRANT` to `orion_readonly` is enough. A comment-only mention stays refused. A grant that only names another role stays refused.
  - Evidence: `test_every_gate_grant_file_has_a_real_grant_to_the_role`. The wrapper was not run.

## Restart required

```text
No restart required.
The cron install and the camera-naming GRANT are not restarts. Both wait. The session hook starts naming unrecorded grants when the primary checkout has this file. Getting it there is a pull, and a pull on that checkout is a deploy.
```

## Risks / concerns

- Severity: low
- Concern: `hidden=` goes from 41 to 55. Someone reading the count as a failure would think the gate got worse. It did not. HIDDEN is not a failure.
- Mitigation: a finished `--line` stays `ok ... hidden=55 uncovered=2` when nothing else is wrong. The two live runs that finished, and the rested run, printed that.
- Severity: medium
- Concern: issue #4356 asks for three back-to-back runs that all print ok. The third of three exited 2 on the personality-choice shape query, under back-to-back load. The sweep itself was not the reason.
- Mitigation: the rested run printed ok, including that check. The new error helper names stderr on the next exit 2. This does not raise that query's timeout. Not closed.
- Severity: low
- Concern: once the cron is installed, a sweep still holds the deploy lock for the sweep. A rested sweep was about three minutes. The cap is ten minutes, then the helper is killed and the lock drops.
- Mitigation: `SWEEP_TIMEOUT_S` is 600, under the deploy helper's 1500 seconds and under the two-hour lock wait. The cron is not installed in this pull request.
- Severity: low
- Concern: the two-hour cron and the session hook do nothing until this is on the primary checkout. Until then an unrecorded grant is still invisible between deploys.
- Mitigation: the installer refuses to write the line when the runner is missing from that checkout. The wrapper refuses a file that is not the blob on origin/main. Raw docker psql can still apply a grant.
- Severity: low
- Concern: the camera-naming view includes `answer`, which can be a household name. The public pull request must not paste one. The test fixture is `ada`. For `vision_person_confirm`, the guessed name is the second half of `source_ref`, which the view shows in full.
- Mitigation: the view is not applied. `answer_detail`, the picture columns, and the base table stay out. Applying it is a separate yes.
- Severity: low
- Concern: after that apply, `named_anywhere()` already names the view and `GRANT_FILES` still does not, so a dropped view is quiet on both checks.
- Mitigation: issue #5488. Do not add the file in this pull request.

`graphify prs --conflicts` on 2026-12-18: no community overlap among the open pull requests. No open pull request edits these gate files.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5479
