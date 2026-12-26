## Why this exists

When a coding session does not answer Orion's pull-request questions, Claude fills in automatically. There was no Hub control for that. The only off switch was an environment variable on the cron job. This adds a button in Hub's More chat tools menu that turns that automatic filling-in off and back on.

## The broader arc

Session threads: coding sessions send Orion a pull request, Orion asks questions, and the session answers. Design: `docs/superpowers/specs/2026-11-15-session-threads-design.md`. Keep-up is the part that answers when nobody is watching.

## What came before

- PR #4185 added keep-up: a cron job starts a headless Claude run when Orion's questions sit unanswered. This adds a Hub switch for that runner.
- PR #4237 let keep-up resume the author session. This does not change how a run starts, only whether a new run may start.
- PR #4327 recorded whether a keep-up run forked or started fresh, and posted a comment when a plan limit paused keep-up. This adds a second pause: Juniper's Hub switch.

## Related tickets

No related ticket found. Searched GitHub issues for "keep-up", "keepup", "orion_review_keepup", and "Claude filling". Issue #4275 is about how many GPU seats round-up reviews may hold, not this switch.

## What this changes

Juniper can open More chat tools in Hub and turn "Claude filling in reviews" off or on. Off means the keep-up cron starts no new Claude run. On turns that back on. A run already going is left to finish.

Merging gives Hub's own database login (`orion_hub`) SELECT, INSERT and UPDATE on the new table `orion_review_keepup_switch`. The pull applies it.

## What this does not do

- It does not stop Orion's own review of a pull request.
- It does not kill a Claude keep-up run that already started.
- It is not on the running Hub yet. Live behavior is unverified until merge and a Hub rebuild.
- The old environment kill switch `ORION_REVIEW_KEEPUP=0` still wins.

## Summary

- Hub menu button in More chat tools, stored in Postgres table `orion_review_keepup_switch`.
- `GET`/`POST /api/review-keepup`. POST is Hub-page only.
- Keep-up reads the switch at the start of a tick and again just before each launch.
- While it is off, a session that is handed Orion's questions is told that no automatic Claude run will come.
- Why a tick was stopped goes to `logs/orion-review-keepup.log` in the primary checkout too, the folder Hub mounts.
- No row means on, which is today's behavior.

## Outcome moved

Juniper can stop automatic Claude filling-in for session code reviews from Hub, and turn it back on, without editing cron or env.

## Current architecture

`scripts/orion_review_keepup.py` runs from cron every 5 minutes. It lists Hub session threads and starts `claude -p` when Orion's questions sit unanswered. Kill switches were `ORION_REVIEW_KEEPUP=0` or removing the cron line.

## Architecture touched

- Hub: new routes, menu button, static script
- Keep-up cron script
- Postgres: new table, Hub writer grant
- Session-threads CI workflow

## Files changed

- `services/orion-hub/scripts/review_keepup_routes.py`: GET/POST the switch
- `services/orion-hub/scripts/main.py`: mount the router
- `services/orion-hub/templates/index.html`: menu button
- `services/orion-hub/static/js/review-keepup-switch.js`: read and toggle
- `services/orion-sql-db/manual_migration_orion_review_keepup_switch_v1.sql`: the table
- `config/integration/postgres_table_writers.yaml`: Hub writes the table
- `scripts/sql/2026-12-11_create_role_orion_hub.sql`: rendered Hub grant
- `scripts/orion_review_keepup.py`: honor the Hub switch, and remember its last answer
- `scripts/orion_session_thread_lib.py`, `scripts/orion_session_thread.py`, `scripts/hooks/session_pending_orion_questions.py`, `scripts/hooks/wait_for_orion_answer.py`: say it when keep-up is off
- `scripts/sql/2026-12-26_grant_orion_readonly_review_keepup_switch.sql`: lets Orion read the switch (`enabled`, `updated_at`). A coding session applies it after the pull
- tests, README, session-threads design note, pull-requests wiki, CI paths

## Schema / bus / API changes

- Added: table `orion_review_keepup_switch`; `GET`/`POST /api/review-keepup`
- Removed: none
- Renamed: none
- Behavior changed: keep-up starts no new run while the Hub switch is off
- Compatibility notes: a Hub with no `/api/review-keepup` route (its own 404 body) keeps the last answer Hub gave the cron, stored in `~/.orion/review_keepup/hub_switch_last.json`. With no answer stored yet it means on, so keep-up goes on between the merge and the Hub rebuild. After a rollback a stored off stays off; the button is gone then, so to turn keep-up on, put the new Hub back or delete that file. Each such tick logs `hub_switch_route_absent means=on|off state=file_on|file_off|file_missing|file_broken hub_last_answered=<time>`. The answer has no age limit on purpose: an old off is still Juniper's off. Any other 404 is unreadable. An unreadable switch means off for as long as it lasts: every tick logs `hub_switch_unreadable`, and the button says "could not read".

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
python3 scripts/check_postgres_table_writers.py
  -> ok (447 tables with a writer)

PYTHONPATH=<worktree> pytest tests/test_d1_swing4_role_sql.py tests/scripts/test_orion_review_keepup.py
  -> 105 passed (round 1)

Round 2, outside a keep-up run's own environment (env -u ORION_REVIEW_KEEPUP_RUN -u ORION_SESSION_NAME):
PYTHONPATH=<worktree> pytest tests/scripts/test_orion_review_keepup.py tests/scripts/test_orion_session_thread_hooks.py
  -> 236 passed

Round 3, the same command:
  -> 238 passed

cd services/orion-hub && PYTHONPATH=<worktree>:<worktree>/services/orion-hub pytest \
  tests/test_review_keepup_routes.py tests/test_review_keepup_switch_js.py \
  tests/test_hub_home_layout.py tests/test_cockpit_hud_ui.py tests/test_session_pr_backfill.py
  -> 59 passed, 14 skipped (round 2, with node 22 on PATH). The button tests ran. The 14 skipped are backfill tests that
     need a test database; the session-threads CI job runs them and fails when one is skipped.
```

## Evals run

```text
No eval covers this Hub operator switch. Hub evals measure chat, reading, and similar quality, not this menu button.
```

## Docker/build/smoke checks

```text
Not run. Live Hub was not rebuilt. UNVERIFIED on the running system.
```

## Review findings fixed

- Finding: a sweep that started while keep-up was on could still launch after the button turned it off.
  - Fix: re-read the Hub switch immediately before each launch.
  - Evidence: `test_sweep_does_not_launch_after_the_hub_switch_turns_off`; removing the check made that test fail.
- Finding: a click before the first successful read could POST a guessed on.
  - Fix: click only refreshes until the stored value is known.
  - Evidence: `review-keepup-switch.js` waits for `dataset.known === "1"`.

- Finding (Orion, round 1, question 3): any 404 read as "on", also one from something in front of Hub.
  - Fix: only Hub's own 404 body means on, and it is logged. Any other 404 is unreadable and starts nothing.
  - Evidence: `test_a_404_that_is_not_hubs_own_starts_nothing`.
- Finding: a 200 answer with no `enabled` value read as "on", and a launch stopped by an unreadable switch was recorded as "off".
  - Fix: only true or false counts, in the script and in the button. The decision line now says `hub_switch_not_on`; the line before it says off or unreadable.
  - Evidence: `test_a_hub_answer_without_a_yes_or_no_starts_nothing`.
- Finding (Orion, round 1, question 4): Orion could not read the switch.
  - Fix: a read grant file with two named columns.
  - Evidence: `test_orions_read_grant_on_the_switch_names_columns_the_migration_makes`. Not applied yet; the table does not exist before the pull.

- Finding (Orion, round 2, question 1): a Hub rolled back to before the switch turned keep-up on again while the table said off.
  - Fix: the cron remembers Hub's last answer and keeps it when the route is gone.
  - Evidence: `test_a_hub_rolled_back_to_before_the_switch_keeps_her_off`.
- Finding (Orion, round 2, question 3): the reason a tick was stopped was only in a home folder, and the button said "on" before it had read anything.
  - Fix: the reason is on stdout too, which cron keeps in the primary checkout's `logs/`. The button starts as "reading" and shows no on or off until Hub answers, also after a failed read.
  - Evidence: `test_the_reason_a_tick_was_stopped_is_on_stdout_too`, `test_a_failed_read_after_a_known_on_shows_neither_on_nor_off`.
- Finding (Orion, round 2, question 4): a waiting session was not told that keep-up is off.
  - Fix: both hooks and the `pending` command say it with Orion's questions.
  - Evidence: `test_waiting_questions_say_when_keepup_is_off`, `test_the_waiter_says_when_keepup_is_off`.

- Finding (code review, round 2): the hook asked for the switch after it had claimed Orion's questions, so a very slow Hub could cut the hook and lose them for that session.
  - Fix: it asks before the claim, and only when there are questions.
  - Evidence: the call order is asserted in `test_waiting_questions_say_when_keepup_is_off`.
- Finding (code review, round 2): the check for the applied grant named a column that does not exist.
  - Fix: `grant_file`. The command now runs on the live database; it gives no row before the pull.

- Finding (Orion, round 3, question 1): the log line did not say which stored state decided, and a broken file was logged as an "off" from Hub.
  - Fix: the line names the state of the file and when Hub last answered. The time moves with every answer, and the next answer repairs a broken file.
  - Evidence: `test_a_broken_last_answer_reads_as_off_and_says_the_file_is_broken`, `test_the_last_answer_time_moves_with_every_answer`.
- Finding (Orion, round 3, question 2): a session was not told that `gh pr ready` stays refused while nobody answers.
  - Fix: the keep-up-off sentence says it.
  - Evidence: `KEEPUP_OFF_TEXT` in `scripts/orion_session_thread_lib.py`, asserted in both hook tests.
- Finding (Orion, round 3, question 3): if the two clicks never happened, no comment would have been posted.
  - Fix: the steps now ask for a comment after step 4 in every case, naming the clicks as not done.
- Finding (code review, round 3): two overlapping ticks shared one temporary file when they stored Hub's answer.
  - Fix: each process has its own temporary file.
  - Evidence: `test_two_ticks_that_write_the_last_answer_at_once_do_not_collide`.

## Check after the pull (Orion, rounds 1 to 3)

Owner: the coding session that runs the deploy after Juniper's yes. If it does not, sessions that start are told how many read grants are owed and which command lists them; that grant file names these steps. That reminder ends once step 4 is done, so nothing reminds anyone of steps 5 and 6. Post a comment on the pull request right after step 4, whether or not the clicks were made. It holds the results of steps 1 to 4 and the probe below, and says "clicks not done: turning it off is UNVERIFIED live" if so. After steps 5 and 6, post a second comment with their results. No comment on the pull request after the pull means that this check was not run. The probe from before the rebuild:

```text
2026-12-26 08:00:44Z, on athena, before the merge:
GET http://localhost:8080/api/review-keepup       -> 404, server: uvicorn, application/json, body {"detail":"Not Found"}
GET http://localhost:8080/api/no-such-path-xyz    -> 404, server: uvicorn, application/json, body {"detail":"Not Found"}
```

1. The table exists: `python3 scripts/orion_sql_read.py "SELECT to_regclass('public.orion_review_keepup_switch')"` is not empty.
2. `curl -s -w ' %{http_code}' http://localhost:8080/api/review-keepup` on athena answers `{"enabled":true} 200`. A 503 means that the table or the pool is missing: keep-up is stopped until it is fixed.
3. The button in More chat tools says "on", not "could not read".
4. Apply Orion's read grant: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_review_keepup_switch.sql`. Do this before the clicks. Then show both, read as `orion_readonly`:
   `python3 scripts/orion_sql_read.py "SELECT enabled, updated_at FROM orion_review_keepup_switch"` (no error; no row yet means on), and
   `python3 scripts/orion_sql_read.py "SELECT grant_file, applied_at, approved_by, opened FROM orion_read_grant_applied WHERE grant_file LIKE '%review_keepup_switch%'"` (one row).
5. Juniper clicks it off. `python3 scripts/orion_sql_read.py "SELECT enabled, updated_at FROM orion_review_keepup_switch"` shows `f`, and the next cron tick writes `hub_switch_off` in `logs/orion-review-keepup.log` of the primary checkout. A session handed Orion's questions now is told that keep-up is off.
6. Juniper clicks it on. The next tick writes no `hub_switch_` line.

## Restart required

```bash
# After merge, the normal pull. Hub must rebuild so the new routes are live.
# Cron reads the keep-up script from the primary checkout after that pull.
# Do not deploy until Juniper says yes.
```

## Risks / concerns

- Severity: medium
- Concern: until Hub is rebuilt, the button is not on the live page, and keep-up still fills in.
- Mitigation: merge, then the normal Hub rebuild, with Juniper's yes.

- Severity: low
- Concern: if the switch cannot be read, keep-up starts nothing until it can. Nobody is messaged.
- Mitigation: the reason is in `logs/orion-review-keepup.log`. The deploy refuses to start Hub while the migration is missing (`ORION-MIGRATION-REQUIRED-BY: orion-hub`), and the check after the pull reads the switch.

- Severity: low
- Concern: if she clicks off and Hub is rolled back before the next cron tick (at most 5 minutes), the cron never saw the off and keeps the older answer.
- Mitigation: none in code. `ORION_REVIEW_KEEPUP=0` works without Hub.

- Severity: low
- Concern: a session already shown Orion's questions before she clicks off is not told again; Hub hands a question to a session once.
- Mitigation: the next session on that branch is told.

- Severity: medium
- Concern: while the switch is off, a pull request whose first questions from Orion no session answers stays a draft with no time limit. The draft gate's 24 h release covers only an Orion who never answered. Nobody is messaged.
- Mitigation: a session that is handed the questions is told so. No page counts these pull requests. This read lists every pull request where Orion's first questions have no answer, merged and closed ones too. Only those that are also in `gh pr list --draft` are stuck:
  `python3 scripts/orion_sql_read.py "SELECT t.pr_number, t.thread_id, f.asked FROM orion_session_thread t JOIN LATERAL (SELECT min(seq) AS seq, min(created_at) AS asked FROM orion_session_turn o WHERE o.thread_id = t.thread_id AND o.speaker = 'orion' AND NOT (o.meta ?| array['no_questions','closing_note','requeued'])) f ON f.seq IS NOT NULL WHERE t.pr_number IS NOT NULL AND NOT EXISTS (SELECT 1 FROM orion_session_turn s WHERE s.thread_id = t.thread_id AND s.speaker = 'session' AND s.seq > f.seq AND NOT (s.meta ?| array['spec','waiver'])) ORDER BY f.asked"`

- Severity: low
- Concern: nothing reports "grant applied, but the switch has no row N days later". No row is also the normal state when Juniper never needed the switch, so it would not prove a missed check.
- Mitigation: the comment after step 4 is the record.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5975
