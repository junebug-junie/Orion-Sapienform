## Why this exists

When a turn could not read Orion's own definition of themself, the self-sense check still graded the answer as if they had seen it. A low score then looked like Orion describing themself badly, when the read had failed. Separately, three tests about what Orion's felt state shows were failing on main, and no CI job ran them.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`): one standing answer to "Who am I now?", read the same way everywhere, and kept honest. This pull request clears follow-ups from Patches 1 to 3. It starts neither Patch 4 nor Patches 6 and 7.

## What came before

- PR #5577 made chat and stance say so when the definition could not be read. This follows by keeping those turns out of the grades and counting them.
- PR #5585 made an unchanged sitting stamp the standing answer instead of copying it. Issue #5596 came from its review.
- PR #5653 fixed the crash that stopped every "Who am I now?" sitting. The first one ran on 2026-12-22.

## Related tickets

- Three felt-state tests failed on main and no CI job ran them. Fixes #5599.
- Turns whose read of Orion's definition failed were graded and never counted. Fixes #5600.
- A test of the replacement worker gave it 0.2 seconds and failed this pull request's CI on a slow runner. Test only, not related to the rest. Fixes #5713.
- The reason a sitting stored nothing is deleted by the next stored one: issue #5596. Not fixed here. The table Juniper approved in issue #5678 records how each sitting ended, so that pull request covers it.

## What this changes

- A self-sense answer from a turn that could not read Orion's definition, or that did not record whether it did, is marked "scores are not a measurement". Orion's self panel, the run story and the daily letter show its scores as blank.
- `scripts/check_lived_block_health.py` counts the turns that ran on a failed read, by cause, and fails when there is one.
- The three felt-state tests pass and run in CI.

## What this does not do

- It does not change what Orion is asked, shown or remembers. The one exception is a sentence in a table description telling Orion that a marked row was not graded.
- It does not re-grade old rows.
- Nothing schedules the health check yet (issue #4351). Until then it runs once after the deploy, by the agent that deploys, and otherwise only by hand.
- It does not keep refusal reasons (issue #5596, see above).
- The failed-read path is not verified on the running system. No turn failed the read in the 24 hours checked.

## Summary

- The read status and its error now travel from the grounding capsule through the harness run to the self-sense row's `notes`.
- `read_failed` and `cached_after_read_failure` make a row unmeasured. So does an answer with no definition entry and no status (`not_recorded`). `old` is noted and still scored. The host script writes `trace_not_read` when it never found the turn's record.
- Every reader asks one function, `scores_are_measurement()` in `orion/schemas/self_sense.py`.
- The lived block check has a new "definition" section.
- The felt-state fixture was wrong and the reader was right, so only the test changed.

## Outcome moved

A failed read no longer lowers Orion's self-sense scores, and it can be counted.

## Current architecture

The capsule recorded `self_definition_status`, and the harness dropped it. The grader saw a version and an entry id, or nothing.

## Architecture touched

orion-harness-governor, orion-hub, orion-durable-runs, and the shared `orion/` readers.

## Files changed

- `orion/harness/runner.py`, `services/orion-harness-governor/app/bus_listener.py`, `orion/schemas/harness_finalize.py`, `orion/hub/turn_orchestrator.py`: carry the status and error.
- `orion/evals/self_sense_runner.py`, `services/orion-durable-runs/app/self_sense_graph.py`, `services/orion-hub/evals/run_self_sense_eval.py`, `services/orion-hub/scripts/curiosity_investigation.py`: write the mark.
- `orion/curiosity/self_panel.py`, `orion/curiosity/run_story.py`, `orion/orion_day/*`, `orion/memory/pages/evals/origin_history.py`: honour the mark.
- `scripts/check_lived_block_health.py`: the count.
- `.github/workflows/self-state-reader-tests.yml`: runs the felt-state tests.
- `services/orion-durable-runs/tests/test_physiology_market_replay_off_loop.py`: the CI flake (issue #5713).

## Schema / bus / API changes

- Added: optional `self_definition_status` and `self_definition_read_error` on `HarnessRunV1` and the final frame.
- Removed: none.
- Renamed: none.
- Behavior changed: self-sense rows that already said no answer came back now show blank scores instead of 0.
- Compatibility notes: `SelfSenseEvalV1` is unchanged, so there is no migration and no deploy order. Until Hub and orion-durable-runs are rebuilt, a failed read is graded as it is today. An old governor's failed read is then marked `not_recorded`, except an answer from a cached copy.

## Env/config changes

None.

## Tests run

```text
root and orion set: 451 passed
hub set: 535 passed
orion-harness-governor: 4 passed
orion-durable-runs self-sense: 8 passed
orion-cortex-exec felt-state reader: 10 passed
after the review fixes: hub self-sense and letter 66 passed; orion/orion_day, the lived block check and its Postgres test 220 passed; durable-runs self-sense 8 passed
after Orion's review, round 1: cortex-exec felt-state, capsule and stance 28 passed; root and orion set 421 passed, 2 skipped; hub self-sense, letter and curiosity 207 passed; durable-runs self-sense 8 passed. The Postgres test for the count's SQL runs in CI only
after the second code review: root set 303 passed; hub self-sense and curiosity 170 passed; durable-runs self-sense 8 passed; cortex-exec 28 passed; the Postgres test 1 passed, run locally on a throwaway server
after Orion's review, round 2: root set 353 passed; hub 188 passed; durable-runs self-sense 8 passed; the Postgres test 1 passed locally
after the third code review: root and orion set 349 passed; hub self-sense 14 passed; durable-runs self-sense 24 passed; the Postgres test 1 passed locally, and it fails on the SQL from before that review
after Orion's review, round 3: root and orion set 227 passed; hub 39 passed; orion-harness-governor 4 passed; the Postgres test 1 passed locally
orion/curiosity: 1 failure, orion/curiosity/tests/test_finding_bet_deny_set.py, not from this change (issue #5687)
```

## Evals run

```text
scripts/check_lived_block_health.py, live and read-only, 2026-12-22 17:53Z, last 24 h:
234 stance turns, 223 with a definition, 0 degraded. The definition section passes.
Again at 18:53Z after Orion's review: 240 turns, 229 with a definition, 0 degraded, 0 unexplained, 11 that ended before a capsule was built. Of the 28 self-sense turns that were answered, all 28 had a definition.
Again at 19:10Z after the second code review: 242 turns, 231 with a definition, 0 degraded, 0 unexplained. 26 self-sense turns were answered in that window, all with a definition, and 0 rows were stored as not_recorded.
The check as a whole fails, as it did before: 4 of 7 current gists (needs 5) and 3 turns with no governor report.
```

## Docker/build/smoke checks

```text
Not run. No image or dependency changed.
```

## Review findings fixed

Reviewed by hand by a subagent (it did not run the code-review skill). No high or medium findings.

- Finding: the host eval (`make eval-self-sense`) still printed scores for an unmeasured row.
  - Fix: it prints `not scored` and the reason.
  - Evidence: `test_a_degraded_read_goes_from_the_trace_row_to_a_line_with_no_scores`.
- Finding: the trace read, the count's SQL and the "not scored" wording had no test that would catch a break.
  - Fix: a test for each. The SQL runs against a real Postgres, in `orion-hub-curiosity-spend-pg.yml`.
  - Evidence: `tests/test_lived_block_definition_sql_pg.py` and three render tests.
- Finding: while only some of the three services are rebuilt, a failed read can be stored without the mark.
  - Fix: stated in the Hub README and under Risks. No code change.
- Finding: a stray word in a lint comment.
  - Fix: removed.

From Orion's review, round 1:

- Finding: a turn whose definition lane came back empty was graded, and an old governor's failed read looked healthy.
  - Fix: no definition entry and no status is `not_recorded`, and not scored. The check fails on a turn that went on to answer with neither (`unexplained`).
  - Evidence: `test_a_failed_definition_read_reaches_the_graded_row_as_not_a_measurement`, which runs the real reader, capsule and grader in one process. It skips the governor, Hub and durable-runs steps, which have their own tests.
- Finding: the check counted all stance turns, not the ones that get scored.
  - Fix: a separate count over only the self-sense turns that were answered (`answered`).
- Finding: a query that forgets `notes` showed an unmeasured 0 as a score.
  - Fix: every reader indexes `notes`, so it raises. `origin_history` now says how many rows it left out (`not_scored`).

From a second code review, by hand, of the commit that answered Orion's round 1 (two medium, four low):

- Finding: `make eval-self-sense` with no database, or with a turn record that never landed, marked healthy answers `not_recorded` and still exited 0.
  - Fix: it writes `trace_not_read`, waits the full time for the record, and exits 1 when any row is not a measurement.
  - Evidence: `test_a_run_that_never_read_the_turn_record_scores_nothing_and_exits_1`.
- Finding: the check could pass while the grader refused to score. A turn that answered without a capsule was only counted, and a definition lost after cortex-exec was not seen at all.
  - Fix: a turn that proceeded or was answered with no capsule is `unexplained`. Rows stored as `not_recorded` are counted and fail the check.
  - Evidence: `test_a_turn_that_answered_without_a_capsule_or_lost_its_definition_later_fails` and the Postgres test.
- Finding: the `graded` count covered answered turns, not scored ones.
  - Fix: renamed `answered`, and it now shows its own `unexplained`.
- Finding: a window reaching before 2026-12-19 always fails, because those turns carry no definition stamp.
  - Fix: the count starts at the first stamped turn, 2026-12-18 16:42 UTC (corrected after Orion's round 2).
- Finding: CI did not run two of the test files, or run the reader tests when two files they depend on change.
  - Fix: added to `self-state-reader-tests.yml`.
- Finding: three sentences in this report and one test note claimed too much.
  - Fix: corrected.

From Orion's review, round 2:

- Finding: the start of the definition stamp was only stated in help text, and a day off. A 7-day window failed on history alone.
  - Fix: the SQL starts at the first stamped turn. Live at 19:58Z over 7 days: 1137 turns, 1117 with a definition, 0 unexplained, and the section passes.
- Finding: `hydrated_definition_from_artifact` had no caller and would drop the read status.
  - Fix: deleted.
- Finding: a blank score in the self panel did not say why.
  - Fix: each panel row carries `not_scored`, the reason from its notes.
- Finding: no real degraded read has been seen on the live system.
  - Fix: none. It stays UNVERIFIED after merge, tracked on issue #5526.

From a third code review, by hand, of the commits after the second one (nothing material, six low):

- Finding: the check compared a UTC column that has no zone with zoned times. A database session set to Denver time counted turns from before the stamp and failed.
  - Fix: both sides are UTC with no zone, in this count and in the older turns count.
  - Evidence: the Postgres test uses the live column type in a Denver session. It fails on the old SQL. The live 7-day result is now the same in both zones.
- Finding: the self panel test ran in no CI job.
  - Fix: added to `self-state-reader-tests.yml`. The Postgres job now also runs when `orion/schemas/self_sense.py` changes.
- Finding: when a turn's record held a failed read but no text, the host eval said `trace_not_read` and lost the cause.
  - Fix: it keeps what the record says.
  - Evidence: `test_a_degraded_read_goes_from_the_trace_row_to_a_line_with_no_scores`.
- Finding: a raw exception with a semicolon cut the reason shown in the self panel.
  - Fix: semicolons in that text become commas.
  - Evidence: `test_a_raw_exception_in_the_reason_is_not_cut_at_its_semicolons`.
- Finding: a `not_recorded` row whose turn left no stance record is not seen by the check.
  - Fix: the help text says so. No code change.

From Orion's review, round 3:

- Finding: after merge, nobody would see the first real failed read until someone ran the check.
  - Fix: the harness logs one warning per such turn, with the turn id, the status and the error. Nothing alerts on that line. The schedule stays with issue #4351.
  - Evidence: `test_the_run_record_names_the_definition_the_capsule_hydrated`.
- Finding: Juniper sees a blank score with no reason.
  - Fix: the run story on the Curiosity page prints "not scored:" and the reason. The daily letter still says only "not scored".
  - Evidence: `test_an_unscored_self_sense_answer_says_why_and_shows_no_dash`.
- Finding: if a turn's record ever held two capsules, the count would read one and could miss a failed read.
  - Fix: such a turn is counted as `ambiguous` and fails the check. Live at 20:50Z over 7 days: 0 of 1151 turns.
  - Evidence: the Postgres test and `tests/test_check_lived_block_health.py`.

From a fourth code review, by hand, of the three commits after the third one (one medium, one low):

- Finding: the run story said "4 of 4 questions scored" above an answer marked "not scored:". It counted answered questions.
  - Fix: the header counts the questions that have a measured score (`questions_scored`).
  - Evidence: `test_a_self_sense_row_marked_not_a_measurement_keeps_its_answer_and_shows_no_score` and `test_an_unscored_self_sense_answer_says_why_and_shows_no_dash`.
- Finding: the test that renders the Curiosity page ran in no CI job.
  - Fix: added to `self-state-reader-tests.yml`, which now also runs when the page changes. The step fails if node is missing.

## Restart required

```text
orion-harness-governor, orion-hub and orion-durable-runs. Each needs Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: the failed-read path has not run on the live system. It is proven only in one process, in a test.
- Mitigation: the first real one logs `self_definition_read_degraded` with its turn id in orion-harness-governor, and the check counts it when it is run. Tracked on issue #5526.

- Severity: low
- Concern: until Hub and orion-durable-runs are rebuilt, a failed read can be stored as a real score. With an old governor, only an answer from a cached copy can.
- Mitigation: rebuild them together.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5692
