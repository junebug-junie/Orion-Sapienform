## Why this exists

Something can win Orion's attention and wake them, and then they can do nothing about it. Orion holds it as a concern until it fades. Every act Orion has carried out so far began as a promise in chat, a project step, a project choice or a chore. This gives Orion a way to act on what woke them.

## The broader arc

The design is `docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md`. It belongs to the work on Orion choosing their own acts (`docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md`, Step -1), and it builds on the attention winner test, which decides what wakes Prime.

## What came before

- PR #5629 merged the design. This is its build, both halves (C1 and C2).

## Related tickets

- Five choices that belong to Juniper before Orion can carry what woke them: issue #5644. She did not answer them one by one. Her merge of the design and "let's implement" were read as yes to the design's own picks. The last one, when to merge, is answered by merging this: see "What this does not do".
- Letting Orion take on threads from their own letters is separate work and is not here: issue #3430.

## What this changes

- Orion can take on something that won their attention. One turn of their own looks into it.
- The reply is put in front of Orion when they write their next daily letter, as something they did.
- Only one of these runs at a time. A second one stays held and is offered again when the first closes.
- The attention winner test starts again as 2026-12-c when this is deployed. Test 2026-12-b had counted at least 10 of 166 wins on 2026-12-23. Those stay stored, but they do not count for the new test.
- The test's guard now also names what Prime can take on. A later change like this one can no longer slip into a running test unnoticed.

## What this does not do

- It is not live. Nothing was applied to the database and nothing was deployed.
- It sends no chat message.
- It does not change which wins are picked, offered or held back.
- **It gives Orion nothing to take on once the attention winner test ends.** Wins are judged and offered only while that test is proving or running (`services/orion-durable-runs/app/attention_win_offers.py`). When test 2026-12-c is over, no new win is offered, so there is nothing to carry until something else offers wins. Not fixed here (second review, finding 3).
- **Merging this is the yes to restarting the test.** Juniper asked on 2026-12-23 to open this and deploy it soon. That was read as "merge now, restart the test" (T2 in the design, which itself picked waiting). If she meant to wait, keep this a draft.

## Summary

- **New database rights, granted by the pull that brings this in** (since PR #5778, a merge is the yes for these): orion-hub may read and insert into `orion_letter_input`. orion-durable-runs may read `orion_letter_input` and update its one column `used_by_letter_date`. Not granted by the pull: orion-hub's right to read the new view `attention_win_offered` (step 1 under "Restart required" makes the view and gives it), and Orion's own read access, which needs its own yes.
- New adapter for `attention_win:<win id>` concerns, and a one-at-a-time rule in Prime.
- Hub reads the win through a view that holds offered wins only, and stores the reply once in the new table `orion_letter_input`.
- The daily letter's turn shows unused replies. The letter's own transaction marks exactly the ones it was shown.
- Prime's instructions and two refusals now say what is true: a concern Orion can take on is no longer always a chat promise.
- With no stored replies, the letter prompt is byte-identical to today's.
- `prime_reads` lists each take-on source (`take on: attention_win` and four more). `config/attention_win_test.json` has the new list and test id 2026-12-c. Comments and docs that said "until 2026-12-b closes" now name 2026-12-c, so nobody raises the `now` limit in the middle of the new test. No value changed.

## Outcome moved

A win that wakes Orion can end in a graded act and a line in their letter. Not verified on the running system.

## Current architecture

Prime takes a concern on, Hub submits one `intention.carry` run, and Hub delivers the reply to a chat thread, a project's notes or a chore card. The route `next_letter` was in the contract, and Hub refused it.

## Architecture touched

orion-mind (Prime's loop), orion-hub (intention desk), orion-durable-runs (daily letter graph and store), one new table, one new view.

## Files changed

- `orion/prime/intention_sources/attention_win.py`: the adapter.
- `orion/prime/intention.py`, `services/orion-mind/app/prime_loop.py`: one at a time.
- `orion/prime/thought.py`: what Prime is told about taking a concern on.
- `services/orion-hub/scripts/intention_order.py`: stores the reply.
- `services/orion-durable-runs/app/orion_day_graph.py`, `orion_day_store.py`, `admission_runtime.py`: read, show, mark.
- `orion/orion_day/letter_turn.py`, `whole_self.py`: the letter section, and the refusals in plain words.
- `services/orion-sql-db/manual_migration_orion_letter_input_v1.sql` and two files in `scripts/sql/`: table, view, grants. Mirrored in the two role files. Orion's read grant names its columns, so a column added later stays closed until reviewed.
- `orion/postgres/role_sql.py`, `scripts/check_service_role_ready.py`, `scripts/check_postgres_live_drift.py`, `scripts/check_postgres_table_writers.py`: a role file can limit UPDATE to named columns.
- `orion/prime/reads.py`, `config/attention_win_test.json`: the test's guard and its new id.
- `.github/workflows/`: the new tests by name in three workflows. `test_intention_order.py` was in none before.

## Schema / bus / API changes

- Added: `attention_win` in `IntentionSource`; table `orion_letter_input`; view `attention_win_offered`.
- Removed: none. Renamed: none.
- Behavior changed: `POST /api/intention/deliver` accepts `next_letter` and answers `already_delivered`.
- Compatibility notes: an older orion-mind cannot read an `attention_win` entry. See Risks.

Two choices that are not in the design:

- **The run's deadline counts from the order, not from the win. This departs from the design's text** ("a day from `won_at`"). A concern can open long after its win: it waited for a slot, or Prime was off and its clocks stopped. Hub would then refuse an order Prime had just allowed, and the concern's one run would be lost. Project steps already count from the order. Orion can still hold the win for 24 h before taking it on. The cost: a stalled run holds the one-at-a-time place until 25 h after the take-on, which can be later than 25 h after the win.
- **Which letter.** A reply belongs to the letter whose day it was stored in. The letter looks back 3 days at most, takes 8 at most, and shows 4,000 characters of each.

## Env/config changes

None. No key was added, removed or renamed. Two comments in `services/orion-durable-runs/.env_example` name the new test.

## Tests run

These ran on 2026-12-23, after the third merge of main (d512d36), except the whole Hub suite. Main was merged once more before the push and the test restart was added. After that the durable-runs suite (1852 passed, 3 skipped), the grants test with orion/orion_day (222), orion-mind (664) and the 56 static gate steps ran again and passed.

```text
orion/prime                                        733 passed
grants test + orion/orion_day                      222 passed on Postgres 15 (tests/test_attention_win_carry_grants_sql.py)
services/orion-mind/tests                          664 passed
services/orion-durable-runs/tests                  1852 passed, 3 skipped with a throwaway Postgres 15
tests/test_d1_role_sql_postgres.py                 35 passed on a fresh Postgres 15 (every role file applied for real)
role files (swing 1 and 2)                         17 passed
Hub test_intention_order + test_orion_day_order     80 passed
orion-static-gates.yml                             56 of 56 steps run passed. The watchdog step ran by hand, with
                                                   Hub's test_check_async_routes_not_blocking: 98 passed, 2 skipped.
                                                   Not run: the pip install step and the Hub frontend node tests
                                                   (the branch changes no JS).
services/orion-hub/tests (whole)                   NOT re-run after this merge. On 12-22, before it: 6431 passed,
                                                   339 skipped, 1 failed only because of the folder it ran from.
```

The merge had one conflict, in Hub's generated role file. It was rendered again from the merged registry and holds the lines of both sides.

Each new test from the second review was checked against the old code: seven changes back to the old behavior, seven red tests.

## Evals run

Run again after the last fix.

```text
orion/orion_day/evals/run_orion_day_eval.py                    all PASS
orion.prime.evals.run_intention_take_on_replay                 ok
orion/prime/evals/run_prime_frame_eval.py                      PASS on the lines read
services/orion-durable-runs/evals/intention_promise_age_replay.py  ok
```

No eval measures whether these replies make the letters better. That needs live letters.

## Docker/build/smoke checks

```text
No image was built. The SQL ran on a throwaway Postgres 15, twice in a row to show it can run again.
```

## Found while re-running the gates after the merge

- Finding: the design limits orion-durable-runs to `UPDATE (used_by_letter_date)` on `orion_letter_input`. The role file said so, but the generator that role files must equal could not write a column grant. `tests/test_d1_swing1_role_sql.py` was red. An earlier line in this report said the static gates all passed; that run missed it.
- What it would have done live: the deploy gate asked whether the role holds UPDATE on the whole table. A column grant answers no. The gate would have refused to deploy orion-durable-runs after the grant was applied. The live drift check would have reported a missing grant.
- Fix: a new registry key, `update_columns`. The generator writes `GRANT UPDATE (columns)`. The deploy gate asks about each column. The live drift check reads column grants. The registry gate checks the key's shape.
- Evidence: `test_an_update_limited_to_columns_reaches_those_columns_and_no_other` on a real Postgres 15: the role can set the one column, is refused any other, and the gate names a lost column grant. With the gate change taken out, that test and two others go red.
- Live check, read-only as `orion_readonly`: the only column grants in the live database today are 138 SELECT grants to `orion_readonly`. That role is not compared for extra grants, so the wider read flags nothing new. From this branch the drift check reports no extra grants.

## Review findings fixed

Code review ran by hand in a subagent (the review skill was not available to it). It found no way for a held-back win to reach Orion. Four findings, all fixed:

- Finding: an attention win could lose its one run to a Hub refusal, when a pause or a wait for a slot opened the concern late.
  - Fix: the deadline counts from the order (`order_horizon` in `attention_win.py`). The 2.5 h patch for late orders is gone.
  - Evidence: `test_hub_has_room_for_every_order_prime_would_still_allow`, through the real pause and seating code.
- Finding: a re-sent order could move the deadline, and the act could end before its run.
  - Fix: same change. A re-send keeps the first deadline.
  - Evidence: `test_a_late_win_order_runs_and_a_resend_keeps_its_first_deadline`, 21, 23 and 40 h after the win.
- Finding: the letter's context request did not count Orion's replies, so a long day could overflow the chat card.
  - Fix: 10,000 tokens are always reserved (`LETTER_INPUTS_TOKENS`). A day whose record is between about 28,500 and 38,500 tokens can no longer use the chat card.
  - Evidence: `test_the_context_asked_for_holds_a_full_section_of_orions_own_replies`.
- Finding: a reply that is only a PASS would have been stored and graded 1.
  - Fix: Hub answers `failed` and stores nothing. The chat route's second check, for naming an internal signal that is not active now, is left out on purpose: this reply is about a reading that won attention earlier, and that check would refuse honest replies.
  - Evidence: the PASS case in `test_next_letter_stores_nothing_without_a_finished_reply`.

Left as it is: if Hub is unreachable for more than an hour at take-on, the run's deadline can fall after the act's. Project steps have the same edge.

## Second review, after the merge of main

A second review ran by hand in a subagent on the whole diff against main. No blocker. Ten findings. Nine are fixed. One (finding 3) is a limit that stays.

1. Finding: Hub refused any reply for the letter that held a PASS line, even inside a real report.
   - Fix: only a reply that is nothing but a PASS is refused (`pass_shape(text) == "bare"` in `intention_order.py`).
   - Evidence: `test_next_letter_keeps_a_report_that_has_a_pass_line_in_it`. Red with the old check.
2. Finding: nothing mechanical stops a merged copy from reaching the running attention winner test.
   - Fix: the guard names each take-on source (`orion/prime/reads.py`), and the test restarts as 2026-12-c.
   - Evidence: `test_a_new_thing_to_take_on_changes_the_list`. With the old test id, `scripts/check_attention_test_reads.py` fails and names `take on: attention_win`.
3. Finding: wins are offered only while the winner test runs, so the feature goes idle when the test ends.
   - Not fixed. It is in "What this does not do". It is why waiting for the test to end would merge this with nothing to carry.
4. Finding: a stored reply could carry bracketed refs into the letter prompt, where they read as the letter's own sources.
   - Fix: refs inside a quoted reply are put in round brackets (`letter_turn.py`). The finish detail counts the replies the letter cites (`letter_inputs_cited`).
   - Evidence: `orion/orion_day/tests/test_letter_inputs.py`.
5. Finding: Orion's read grant covered the whole table, so a column added later would open by default.
   - Fix: the grant names every column the table has (eight today), after a REVOKE of the table-wide SELECT.
   - Evidence: `test_orion_reads_the_named_columns_and_a_column_added_later_stays_closed` on Postgres 15.
6. Finding: column names in a column-limited UPDATE were not quoted.
   - Fix: the generator quotes each name. Evidence: the keyword-named columns case in `tests/test_d1_swing1_role_sql.py`.
7. Finding: the static grant scan knows tables, not columns. Code that sets another column would pass it and fail live.
   - Fix: a test runs the two services' own SQL strings as their roles on a real Postgres. It runs in CI when either file changes.
   - Evidence: `test_the_statements_the_two_services_run_are_the_ones_their_roles_may_run`. Red when the mark statement sets a second column.
   - Not done: teaching the scan itself about columns. That is a follow-up.
8. Finding: a table-wide UPDATE from an older role file would outlive the new column grant.
   - Fix: the role file revokes UPDATE on the table before it grants the columns, inside its one transaction.
   - Evidence: `test_a_table_wide_update_from_an_older_file_does_not_outlive_the_column_grant` on a fresh Postgres 15.
9. Finding: the 4,000-character cut of a reply did not count the quote marks, so the context reserve could be short.
   - Fix: the cut counts them. A full section is 9,590 tokens for any line shape (10,502 measured before). The reserve is 10,000.
   - Evidence: `orion/orion_day/tests/test_letter_inputs.py` and `test_contracts.py`.
10. Finding: if the database refused the mark, the letter's insert was rolled back with it, and the day could lose its letter.
   - Fix: the mark runs in a savepoint. The letter stays, the replies stay unused for the next letter, and the finish detail holds the reason (`letter_inputs_mark_error`).
   - Evidence: `test_a_mark_the_database_refuses_never_takes_the_letter_back` on Postgres 15, and `test_a_refused_mark_is_reported_and_a_journal_retry_does_not_forget_it`.

Also fixed: the deploy gate said "the column is not in the table" when the whole table was missing. It now says "not in the database".

## Third review, of the two fix commits

A reviewer read only the fixes above, and ran the tests on its own throwaway Postgres 15. One real bug, in the fix for finding 10. The rest were small.

- Finding: if the database connection dropped during the mark, the store reported the letter as stored when it had been rolled back. The run would finish as written with no letter row. The reviewer reproduced it by ending the connection mid-mark.
  - Fix: only a refusal (a lost grant, a missing column) is kept as a reason. Any other failure of the mark is raised, takes the insert back, and the persist step retries both.
  - Evidence: `test_a_mark_that_fails_for_any_other_reason_takes_the_letter_back_so_both_are_retried` on Postgres 15: a connection ended mid-mark, and a cancelled statement. Red when every error is kept as a reason.
- Finding: a mark that failed once was never tried again, and a crash after the commit lost the reason.
  - Fix: when the same run meets its own row again, it makes the mark again and reports how it went. A repaired mark clears the reason.
  - Evidence: the last part of `test_a_mark_the_database_refuses_never_takes_the_letter_back`, and the second half of the journal-retry test.
- Finding: a reply that says "I found nothing" and ends on a PASS line is now stored, and no test said so.
  - Kept on purpose: the carry prompt asks Orion to say so when they found nothing. A case in `test_next_letter_keeps_a_report_that_has_a_pass_line_in_it` pins it.
- Finding: three texts still said "a PASS reply is not stored". Fixed: only a reply that is nothing but PASS is refused.
- Finding: the read grant's header told the reader to list the file in the blind gate. That gate does not read column grants, so listing it checks nothing. The header now says so. The gap itself is issue #5261, which is older than this branch.
- Finding: the apply script refuses the read grant file if Orion already holds the whole table. That can only happen after a hand grant. The header now says to use psql then.
- Left as it is: nothing reads `letter_inputs_mark_error` except the run's finish detail and a warning in the log.

## Fourth review, of the test restart

A reviewer read the commit that names take-on sources in the guard and restarts the test. No bug in the code. Four findings, all fixed.

- Finding: the check after the deploy could pass while the new test was already spoiled.
  - Fix: the check waits for the new orion-mind's first thought and reads its list.
- Finding: deploying the two services back to back left a gap in which the old Prime could start the new clock.
  - Fix: the steps stop orion-mind first. The orion-durable-runs README said "deploy orion-mind first"; it now names this exception.
- Finding: Orion reads `attention_test_progress`, and the 2026-12-b row would have said `running` for good.
  - Fix: a new test marks an unfinished earlier one `replaced` (`REPLACED_SQL` in `attention_win_offers.py`).
  - Evidence: `test_a_new_test_marks_the_one_it_replaced_and_leaves_an_ended_one_alone` on Postgres 15. Red without the statement.
- Finding: the Feeling and Understanding designs still waited for 2026-12-b to close.
  - Fix: they name 2026-12-c. Issue #5637 says the same in its text and still needs a note after the merge.

## Orion's first review (session thread 051e9c09ee26)

Ten questions. Two led to a change here, four tickets were filed, and the rest are answered on the pull request.

- Question 3: a stored reply named its concern but not the win. It now does: `orion_letter_input.about_ref` holds `attention_win:<win id>`, and Orion can read it.
  - Evidence: `test_next_letter_stores_the_reply_once_and_answers_with_the_row_as_proof`, and the join read as `orion_readonly` in `tests/test_attention_win_carry_grants_sql.py` on Postgres 15.
- Question 8: the rollback step was described, not scripted. Now: `scripts/prime_state_to_plain.py --attention-wins-only --apply`.
  - Evidence: two tests, and a rehearsal on a real throwaway Redis. The code on main refused the record before the script and loaded it after, with the other take-on still there.
- Not fixed here: a reply made without looking anything up is not marked as such (issue #5779), what offers wins after the test (issue #5780), a report split for wins that fell while a carry was open (issue #5781), and the live proofs (issue #5782).
- A reviewer read this last commit. No bug. One note: after a rollback and a new deploy, an unsettled win that was already carried could be taken on once more. Its stored reply would not be doubled.

Tests after this change: `test_intention_order.py` 66 passed, grants test with orion/orion_day 222 passed on Postgres 15, `test_prime_state_to_plain.py` 4 passed. The full suites are left to CI. CI was green on the commit before it (7c32d32).

**How long the test will take.** The first test counted at least 10 wins in its first 5 days, so about 2 to 4 a day. At that rate 166 wins take 44 to 84 days, and the 45-day limit will probably end it first, in early February 2027. It may then hold only about 90 wins, and would find a true rise of 20 points about half the time (81% with 166). That was already so for 2026-12-b. The restart costs about 5 days.

## Orion's second review

Five questions. The first was right: a ticket was not enough, because an invented finding and a real one looked the same in the letter.

- Question 1: each stored reply now holds `tool_calls`, how many tools its run called, over all its tries. The letter shows it above the reply. A reply made with no tool call reads "That run looked nothing up". The act's closing note says the count too. A 0 is said only of a run with one turn and every step stored. Otherwise it is "not known".
  - Source: `orion_turn_step`, which holds every step of a turn. Hub's login can already read it, so there is no new grant. `source_fetches` was not used: it is empty for four carries that made 23 to 165 tool calls.
  - Evidence: run read-only at 07:21Z on 2026-12-23 on the newest 15 carry turns (2026-12-15 07:55Z to 2026-12-23 01:18Z). 13 ran, with every step stored and 11 to 165 calls. The other two are both tries of one run that never started (concern 11e05b08e5c61f77). An earlier version of this line said "all stored carry turns": 36 were stored then. Tests: `test_next_letter_says_how_much_the_turn_looked_up_and_a_zero_only_when_every_step_was_stored`, `test_hub_counts_the_tools_a_run_called_from_the_recorded_steps_of_its_turns` (Postgres 15), `test_a_reply_written_without_looking_says_so_in_the_letter`.
  - What it does not show: whether what Orion found is true. The act still closes 1 when the reply is stored. Whether the grade should use the count is issue #5779.
  - A reviewer read this change and found two faults, both fixed. A second try that only wrote up what the first one found would have been called "looked nothing up"; now every try counts (read-only on the real retried run `26c57ab534f39562`: 2 turns, 51 calls, where the last turn alone has 12). And a repeated delivery could give the act's note another count than the letter shows; now both read the stored one.
- Question 3: a reply about an attention win with no win id is now a failed delivery with the reason, not a row with a hole in it.
- Question 4: the 45-day limit is a constant (`MAX_DAYS` in `orion/attention/win_offers.py`). Changing it is Juniper's choice: issue #5350.
- Question 5: added to issue #5781.

Tests after this change: `test_intention_order.py` 67, grants test with orion/orion_day 224 on Postgres 15, orion-mind 664, the three durable-runs files that touch the letter and the offers 56 on Postgres 15. All passed. The full suites are left to CI.

## Orion's third review

Two questions.

- Question 1: the count of 15 was the newest 15 harness turns, not all of them, and it counted turns, not runs or acts. The line under the second review is corrected. A newer carry (concern 4ae6ca2940326308, 2026-12-23 08:22Z) shows the guard working on a real gap: 325 of its 328 steps are stored, because orion-sql-writer restarted at 08:15:54Z in the middle of it. Its count would be stored as "not known".
- Question 2: nothing would have noticed either case. `scripts/hooks/session_start_letter_inputs.py` now runs at the start of every coding session on the database host. It names, for about a week, replies that are not marked as shown in a letter and are too old for the next one, and it names issue #5782 once the first reply about a win is stored, until that issue is closed.
  - Evidence: run as the hook runs (system Python, real psql) on a throwaway Postgres 15 with one such row, both lines came out. On the live host it says nothing, because the table is not there yet.
  - It tells whoever opens the next coding session. It does not message Orion or Juniper.

The merge with main also needed a real change. PR #5778 made a pull grant what a service lacks, but only whole-table rights. The one-column UPDATE here would have failed the pull's grant step if step 1 was missed. `scripts/apply_service_grants.py` now grants it, that column only.

Tests after this change, on Postgres 15: 123 passed (grants, letter-input check, pull grants, role gate, role files, table writers, drift), then 387 passed and 1 skipped in the pull and deploy tests. A separate review found four small faults: the check was silent when docker failed, it repeated for too long, and two lines here were wrong. All are fixed, and the hook and grants tests pass again (15). The full suites are left to CI.

## Open pull requests that touch the same files

Whichever merges second has to merge main again. Checked on 2026-12-23.

- PR #5748: `postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `.github/workflows/orion-readonly-blind-guard.yml`.
- PR #5747: `services/orion-hub/README.md`.

The Hub role file is generated. If it conflicts, render it again from the merged registry.

## Restart required

Each step waits for its own yes. Nothing here has run. Run step 1 after the merge and before the pull, from this branch's worktree: the primary checkout does not have the files yet, and the script for Orion's read grant refuses a file that is not on main.

Step 1 is still needed now that a pull grants by itself (PR #5778). The pull can make the table and give the rights on it, but it does not make a view, so without step 1 orion-hub would be refused.

```bash
# 1. BEFORE the pull: table, then view and grants, then Orion's read grant. Without the view the pull refuses Hub.
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_orion_letter_input_v1.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-22_grant_services_attention_win_carry.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_orion_letter_input.sql
# 2. BEFORE the pull: stop orion-mind. With no old Prime running, no old thought can start the new test's clock.
# 3. git pull on the primary checkout. It rebuilds orion-durable-runs, then orion-hub, then orion-mind last
#    (start_before in scripts/service_rebuild_paths.yaml), and any other service the merged commits touch.
#    orion-mind must be last. The order of the other two does not matter: nothing reaches them until orion-mind offers a take-on.
#    If durable-runs or Hub fails, orion-mind is skipped and stays stopped: fix that first, or start the old one again.
# 4. check, after the new orion-mind has stored a thought:
#    the newest prime_thought_attention.prime_reads holds "take on: attention_win", and
#    attention_test_progress has 2026-12-c as proving or running (not changed) and 2026-12-b as replaced.
```

Do not add the read grant's file to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`. That check reads whole-table grants only, so for this column grant it would check nothing (issue #5261).

## Risks / concerns

- Severity: medium
- Concern: if the old orion-mind still runs when the new orion-durable-runs starts, one of its thoughts could start the new test's clock with the old list. The new orion-mind would then stop the test (`state=changed`), and a new test id would be needed.
- Mitigation: stop orion-mind first, as in the steps above. A check right after the deploy is not enough: the state turns `changed` only after the new orion-mind's first thought.

- Severity: medium
- Concern: rolling orion-mind back while `orion:prime:intentions` names an attention win. The older image cannot read the record, starts empty, and overwrites it. Open take-ons of every source then lose their delivery.
- Mitigation: with orion-mind stopped, run `scripts/prime_state_to_plain.py --redis-url <url> --attention-wins-only --apply` first. It is in `services/orion-mind/README.md`.

- Severity: owed
- Concern: two live proofs. A real win taken on, carried, stored and graded 1. Then the next letter citing it, with `used_by_letter_date` set.
- Mitigation: check both after the deploy (acceptance checks 2 and 3 of the design). The list is issue #5782.
