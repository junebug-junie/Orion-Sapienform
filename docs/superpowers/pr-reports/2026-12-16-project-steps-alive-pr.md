## Why this exists

Orion's projects stop moving about a week after they open, and nothing says so. Two separate bugs do it. The step deadline was counted from the day the project opened, and a new project concern could get an id that was already used, which Prime refuses. The one active project, `proj_cd9565849021`, has had no closed step since 2026-12-15 07:56Z.

Steps were also blind. No step was shown a plan, and the list of earlier steps never reached the prompt.

## The broader arc

Orion picks their own projects and works on them, at times with hecate's power. Design: PR #5259 (merged), file `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`. This is part 1 of 4: keep a project alive once it exists. Juniper approved building part 1 on 2026-12-16. Part 2 is approved and starts after this merges (issue #5273). Parts 3 and 4 are not approved.

## What came before

- PR #4684 proved live that a project step runs and closes, and pointed the dig brief at project folders. This makes those steps continue past the first week.
- PR #4526 fixed a date that made step rows fail to save. This adds columns to the same row.
- PR #4971 made a refused step name the commit it missed. This keeps those notes and adds new ones.

## Related tickets

- A project stops getting steps 7 days after it opens. Fixes #5258
- A new concern can reuse a finished id, so Prime refuses the step. Fixes #5263
- The live proof of both fixes is owed after the deploy: issue #5270.
- A project should restate why it exists, on a cadence, and may always stop. This builds the cadence. The ticket's own check (two weeks unattended, then a cold Orion continues) is not proven, so it stays open: issue #4229.
- Two places cut off a refused step's note. This fixes the one in the step prompt, not the experience label: issue #5000.
- A project whose steps keep producing nothing is not flagged anywhere. Found in Orion's review, not built here: issue #5272.
- After git packs a project folder, Hub cannot read its commits. This patch leans on those reads more than before: issue #4839.

## What this changes

- A project gets steps for as long as it is open.
- Every step sees the project's `PLAN.md`, or is told there is none, and sees the last 3 steps.
- A step that only edits the plan no longer counts as work done.
- A step that did work but left the plan alone still counts. The next step is told the plan is behind.
- Every 5th step starts with a review: Orion compares the work with the project's original words and writes `on_purpose`, `drifted` or `stop`.

## What this does not do

- Orion cannot pick a project or use hecate with this. Those are parts 2 to 4.
- It does not check that a review's verdict is right. It checks that the quote is in the project's own words and that the commits exist. The next prompt says the verdict is Orion's own and unchecked.
- A `stop` verdict closes nothing by itself. Orion still runs `project close`. Until then every step reminds them.
- Nothing here has run on the live system.

## Summary

- The step deadline is 7 days from the order. A re-sent order keeps the deadline of the run it already has.
- A concern id is built from the project and the moment the concern opened. A concern stuck on a finished id is ended and replaced on the same tick.
- One close rule, `judge_step`, looks at which file names the commits changed.
- Hub shows the plan and the last 3 steps in every step prompt, and asks for a review on every 5th step.
- Migration v5 adds 5 nullable columns to `orion_project_step`.

## Outcome moved

A project older than 7 days can get a step again, and a step knows what came before it. Shown by tests, UNVERIFIED live.

## Current architecture

Prime (in orion-mind) holds one concern per project and orders a step. Hub builds the prompt, starts the run in orion-durable-runs, and closes the step from the folder's git HEAD. The deadline came from the project's `opened_at`. The concern id came from a fixed list, minus the last 20 concerns. The list of earlier steps was read but came out empty: Hub expected a dictionary and the database library returns its own row type. Seen live in the prompts of 2026-12-13 17:59Z and 2026-12-15 07:50Z.

## Architecture touched

orion-hub and orion-mind, the shared packages `orion/dig` and `orion/prime`, and the table `orion_project_step`.

## Files changed

- `orion/dig/project_plan.py`: new. Reads the plan, the review and the changed file names, without running git
- `orion/dig/project.py`: the close rule, the new columns, safer file reads
- `orion/prime/project_concerns.py`, `services/orion-mind/app/prime_loop.py`: fresh ids, and replacing a stuck concern
- `orion/prime/intention.py`, `orion/prime/intention_sources/project_step.py`, `turn_promise.py`: the deadline from the order
- `services/orion-hub/scripts/intention_order.py`: plan, earlier steps and review in the prompt; the close
- `services/orion-sql-db/manual_migration_orion_project_v5.sql`: the columns
- `orion/schemas/intention.py`, `config/integration/organs.yaml`, `orion/dig/README.md`: comments and docs
- `.github/workflows/orion-sql-writer-tests.yml`, `orion/dig/tests/test_project_step_pg.py`: the real migrations and insert against Postgres in CI
- tests beside each

## Schema / bus / API changes

- Added: `orion_project_step.plan_updated`, `review_verdict`, `review_quote`, `review_commits`, `review_refused`. All nullable, no backfill. NULL on an older row means "not recorded".
- Removed: none
- Renamed: none
- Behavior changed: a commit of only `PLAN.md` or `REVIEW.json`, or of no files, closes `produced=0`. Project concern ids have a new form.
- Compatibility notes: no bus contract got a new field. Old code works with the new columns. New Hub code does not work without them, so the migration comes first.

Choices the design did not spell out:

- The review is a file, `REVIEW.json`, not a block in the reply.
- `review_refused` is a fifth column. It holds why a due review was not stored. A refused review is not asked for again until the next 5th step.
- A review step may also do work.
- `promised_at` is still the project's `opened_at`, so a project's rank by age does not change.
- Changed names are top level only: a change in `src/a.py` is seen as `src`.
- A stuck concern is replaced on the same tick, unless the project already had its one attempt that day. Then it is the next day.

## Env/config changes

None.

## Tests run

```text
orion/dig + orion/prime + orion/temporal_self: 1649 passed
orion-hub tests/test_intention_order.py: 52 passed (after Orion's review)
orion/dig + orion/prime after Orion's review: 1170 passed, then 2 old tests updated and passing
orion/dig/tests/test_project_step_pg.py in CI, Postgres 16: 1 passed
dig project tests + orion/prime after Orion's second review: 611 passed in 24.63s
project tests + orion/prime after Orion's third review: 600 passed
orion-hub tests/test_intention_order.py after it: 53 passed
orion-mind tests: 521 passed
orion-durable-runs tests (before the review fixes, which touched only comments it reads): 1383 passed, 247 skipped
11 deliberate breaks of the review fixes, in a scratch copy: each one failed a test
```

CI steps run by hand: static gates, Prime tests and temporal-self reader tests passed, partly before the review fixes. The Hub frontend tests did not run, because this host has no jsdom. One run of the dig-kit steps hung in a past-body test and I stopped it. The same folder passed in full in the 1649 run.

## Evals run

```text
the evals inside the orion-prime-tests CI job: passed
```

There is no eval for how good a review is. The first live one is step 5 of `proj_cd9565849021` (issue #5270).

## Docker/build/smoke checks

No image was built. Migration v5, the real insert and the ledger read passed in CI against Postgres 16 and then Postgres 15 (live is 15.19). A dry run of the migration applier against the live database says it would apply v5. UNVERIFIED: v5 applied live, and an actual `dig project close` inside a step turn.

## Review findings fixed

A subagent reviewed the branch against origin/main. The code review skill was not available in its session, so it reviewed by hand. 9 findings. 8 are fixed in commit 23de26663a. The limit behind number 6 stays open.

- Finding 1: odd characters in `REVIEW.json` (a NUL, half a surrogate pair) made the save fail, and Prime would re-send until the deadline.
  - Fix: refusals are cleaned, and a value Postgres refuses ends the attempt.
  - Evidence: `test_a_refusal_can_always_be_stored`, `test_a_value_postgres_refuses_fails_closed`
- Finding 2: a commit of only the review was recorded as "plan only", and the next prompt wrongly said the plan is behind.
  - Fix: its own note, `review only`.
  - Evidence: `test_close_rule_for_plan_and_work`
- Finding 3: a named pipe in a project folder's git files could hang Hub. Older than this branch.
  - Fix: Hub opens without waiting and reads plain files only.
  - Evidence: `test_a_pipe_or_a_bad_path_in_git_metadata_never_hangs_or_raises`
- Finding 4: the live insert, the deadline and the used ids had no test.
  - Fix: tests added.
  - Evidence: `test_the_pool_close_stores_the_plan_and_the_review`, `test_a_take_on_act_outlives_the_run_it_orders`, `test_the_tick_never_mints_an_id_that_was_already_carried_out`
- Finding 5: a step could be marked for skipping a review it was never asked for.
  - Fix: Hub remembers what the prompt asked. After a Hub restart the note says "may not have been asked".
  - Evidence: `test_a_step_is_never_marked_for_skipping_a_review_it_was_not_asked_for`, `test_order_remembers_whether_it_asked_for_a_review`
- Finding 6: once git packs the commits, a review that names one is refused.
  - Fix: only the refusal text, which now names packing. Reading packs is issue #4839.
  - Evidence: none for the new words; `test_changed_names_is_none_when_objects_are_packed_or_ids_are_bad` covers the unread case
- Finding 7: a very long project reason broke the prompt limit and raised an error.
  - Fix: the order is refused, with the reason.
  - Evidence: `test_a_why_too_long_for_the_contract_is_refused_not_raised`
- Finding 8: a byte-order mark made a good `REVIEW.json` read as "not JSON".
  - Fix: it is skipped.
  - Evidence: `test_review_is_stored_only_with_a_real_quote_and_real_commits`
- Finding 9: stale text in comments and docs.
  - Fix: corrected.
  - Evidence: the diff

Orion reviewed the pull request with 13 questions. Fixed from them in commit 160088bf96:

- An unchecked verdict read like a checked one.
  - Fix: the ledger line says "your own judgement, not checked".
  - Evidence: `test_a_verdict_is_shown_as_unchecked_and_a_stop_is_repeated_until_it_is_settled`
- A `stop` that nobody acted on was forgotten after three rows.
  - Fix: every step repeats it until the project is closed or a newer review says something else.
  - Evidence: the same test
- A step whose changed files could not be read looked like a row from before the migration.
  - Fix: the note ends in `(files unread)`, Hub logs `project_step_files_unread`, and `dig project steps` counts both groups.
  - Evidence: `test_project_steps_tells_files_unread_from_the_old_rule`, `test_unread_changed_files_are_logged_and_marked_on_the_row`
- A project could open with a why too long for any step.
  - Fix: `dig project open` refuses a title over 200 or a why over 2000 characters.
  - Evidence: `test_open_refuses_a_why_or_title_the_step_prompt_cannot_hold`
- The insert was only tested against a fake connection.
  - Fix: a CI test on a real Postgres.
  - Evidence: `test_the_real_insert_fails_before_v5_and_round_trips_after_it`
- Orion's second review: a missing migration looked the same as "no step was ever ordered" in `dig project steps`.
  - Fix: `dig project steps` now says when migration v5 is not applied, and what that breaks.
  - Evidence: `test_project_steps_says_when_migration_v5_is_missing`

Orion's third and last review had 4 questions. Fixed from them:

- A wrong SQL statement retried until the deadline, the same as a missing migration.
  - Fix: a missing column, table or grant still retries, because a late migration then lands the row. Any other SQLSTATE class 42 error fails at once.
  - Evidence: `test_a_missing_migration_or_grant_retries_and_a_wrong_statement_does_not`
- Prime's frame said "reply unavailable" for a stuck step and never the reason.
  - Fix: the line prints Hub's reason, up to 200 characters.
  - Evidence: `test_the_frame_says_why_a_taken_on_run_could_not_be_closed`
- A standing `stop` could be read only with SQL.
  - Fix: `dig project steps` prints each project's newest review. Prime still chooses without seeing it. That part is a proposal on issue #5272 and waits on Juniper.
  - Evidence: `test_project_steps_names_each_projects_newest_review`
- The real insert ran on Postgres 16, and live is 15.
  - Fix: that CI job now runs on Postgres 15.
  - Evidence: the CI run on commit fb474016ec passed on Postgres 15

## Restart required

Only after the merge, and only with Juniper's yes. Migration v5 goes first.

A `git pull` on the primary checkout applies the migration, then rebuilds every service the planner lists: orion-durable-runs, orion-harness-governor, orion-hub and orion-mind. Only orion-hub and orion-mind need this change. `dig` runs from Orion's sandbox checkout, which the same pull updates.

## Risks / concerns

- Severity: medium
- Concern: the live path is UNVERIFIED.
- Mitigation: issue #5270 says what to check. `proj_cd9565849021` has 3 closed steps, so the second step after the deploy is the first review.
- Severity: low
- Concern: after git packs a folder (about 6700 loose objects, or a `git gc`), changed names are unread. The step then closes by the old rule, with `plan_updated` empty and a note that says so, and reviews are refused.
- Mitigation: issue #4839. Not seen live so far.
- Issues opened: issue #5270 and issue #5272. Issues closed by the merge: issue #5258 and issue #5263.

## PR link

PR #5271: https://github.com/junebug-junie/Orion-Sapienform/pull/5271
