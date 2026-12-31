## Why this exists

When Orion answers "Who am I now?", nothing records what Orion could not see while answering. Hub gathers the material first. If one to three sources cannot be read, the sitting still runs, and Orion is told which ones are missing. After that the list is gone, apart from a Docker log line that the next deploy deletes. So a half-blind answer looks the same as a whole one. A refused draft leaves nothing that lasts, and neither does a question that was picked but could not start.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). Orion keeps a changing answer to "who am I now", and chat and Prime show it. In the end it replaces the hand-written lines in `orion_identity.yaml`. Patch 4 removes those lines, and it waits on a 14-day trial of these answers. This record is what the trial counts.

## What came before

- PR #5525 added the `self.now` sitting. This adds its record.
- PR #5585 made an unchanged answer stamp the old version again instead of adding a copy. That is why the record is kept per sitting: an unchanged answer has no version of its own.
- PR #5653 fixed the crash that stopped every `self.now` sitting, and made a stuck `self.now` step aside. This extends the step-aside to the two `showing` questions. Orion's review of that pull request asked for most of what is here.

## Related tickets

- Keep what each sitting could not see, and which charter titles it was shown: issue #5678. Juniper approved the design and its defaults on 2026-12-22.
- Keep why a picked question could not start: issue #5682.
- A `showing` question that cannot be read is picked again on every tick and blocks the others: issue #5672.
- Keep why a sitting stored nothing, even after a later sitting succeeds: issue #5596.
- The trial's rule is Juniper's to decide: issue #5679. This only counts for it.
- Found in review and not fixed here: a failed read of the cites makes a well-cited answer look uncited, issue #5694.

Fixes #5678
Fixes #5682
Fixes #5672
Fixes #5596

## What this changes

- Each `self.now` sitting has one row that says what Orion could not see, which charter titles Orion was shown, how it ended, and why.
- `python3 scripts/check_self_now_gate.py` says where the 14-day trial stands. Partly blind answers are listed by missing source and do not count toward the 7.
- `showing.chat` and `showing.prime` now step aside for 30 minutes when their numbers cannot be read, so other questions and naming sittings go on.
- A question that could not start keeps the time, the reason and a count.

## What this does not do

- It is not verified on the running system. Nothing is deployed, and neither database grant is applied.
- It does not change what Orion is asked or shown, the cite checks, or the rule for skipping a sitting.
- It does not store Orion's words, and it does not mark older versions by guessing. A sitting from before the deploy has no row and does not count for the trial.
- It does not judge how good an answer is.
- Orion's sitting prompt does not mention the new table.

## Summary

- New table `self_now_sitting`, one row per sitting. Hub writes it before the turn is sent and completes it by run id, so a Hub restart in between does not lose it.
- Outcomes are `stored`, `reaffirmed` and `refused`, with a reason. No outcome means it never finished.
- "No answer was written" is only recorded when the graph was read. If the graph was down, the row says it could not be checked.
- Three new columns on `curiosity_self_questions` for a pick that could not start. The ask count does not move.
- One step-aside for all three questions, kept per question.
- A read-only script that counts the trial. It prints PROBLEM lines when Hub may not write the table, when the newest sitting left no row, or when there has been no whole answer for 3 days. Orion can run it from their own container.

## Outcome moved

Before: 0 of the trial's facts could be read back after a deploy. After: every sitting that starts leaves a row, unless that first write fails, which Hub logs. Live proof is owed after the deploy.

## Current architecture

`_gather_self_now_material` in Hub builds the material and a map of failed sources. The answer arrives minutes later, in process or through the durable-runs finish event. It is stored, stamped on the old version, or refused. The refusal reason went to one Redis key that the next stored answer deletes. The step-aside covered `self.now` only.

## Architecture touched

orion-hub's curiosity self-inquiry line, and the shared helpers in `orion/curiosity`. Hub writes the table directly, not over the bus: the first row must exist before the turn goes out, and Hub already writes the run's decision row this way.

## Files changed

- `services/orion-sql-db/manual_migration_self_now_sitting_v1.sql`: the table and the three columns
- `scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql`, `scripts/sql/2026-12-22_grant_orion_readonly_self_now_sitting.sql`: the two grants, not applied
- `scripts/sql/2026-12-11_create_role_orion_hub.sql`: the same Hub grant in the role file
- `orion/curiosity/self_now_sitting.py`: the two writes and the outcomes
- `orion/curiosity/self_now.py`, `self_now_gather.py`: the charter file's hash
- `orion/curiosity/self_inquiry.py`: the answer reader can say "the graph did not answer"
- `orion/curiosity/self_question_pool.py`: the skip write
- `orion/curiosity/finding_bet.py`: Orion's finding bets may not be graded on the new table
- `services/orion-hub/scripts/curiosity_investigation.py`: the start and end writes, and the step-aside
- `scripts/check_self_now_gate.py`: the trial's counts
- `config/integration/postgres_table_writers.yaml`: Hub is the table's writer
- `services/orion-hub/README.md`, `.github/workflows/self-question-door-tests.yml`
- Tests: `test_self_now_sitting.py`, `test_self_now_sitting_pg.py`, `test_check_self_now_gate.py`, and changes in `test_curiosity_self_inquiry.py` and `test_self_now_gather.py`

## Schema / bus / API changes

- Added: table `self_now_sitting`; `curiosity_self_questions.last_skip_at`, `last_skip_reason`, `skip_count`
- Removed: none
- Renamed: Redis key `orion:curiosity:self_now:backoff_until` becomes `orion:curiosity:self_question:backoff_until:<question_id>`. The old key expires by itself within 6 hours.
- Behavior changed: `showing.*` steps aside when unreadable
- Compatibility notes: until the migration and the Hub grant are applied, the writes fail with a warning and sittings run as before

## Env/config changes

None.

## Tests run

```text
Hub curiosity, door and sitting tests, with a throwaway Postgres 16: 812 passed
tests/test_check_self_now_gate.py + orion/curiosity/tests/test_self_now_gather.py: 16 passed
orion/curiosity + orion/self_state: 538 passed, 31 skipped, 1 failed (run before the review fixes)
  failed: test_every_intention_lane_writer_is_denied, about orion_project_session. Not touched here; filed as issue #5687
role and read-grant SQL tests: 214 passed, 45 skipped
orion-durable-runs, self and definition tests: 147 passed, 52 skipped
```

After Orion's first review: 24 passed in the sitting tests with a throwaway Postgres 16, 109 passed in those plus the self-inquiry and door tests, 44 passed in the gate, gather, `self_now` and read-only connection tests. After the second code review: 24 passed in the sitting tests with Postgres 16, 17 passed in the gate tests. After Orion's second review: 110 passed in the sitting, self-inquiry and self-question tests with Postgres 16, 20 passed in the gate tests, and 1 failure in `orion/curiosity/tests`, the known one (issue #5687).

36 deliberate breaks of the code each turned at least one test red. Examples: the start write removed, a crash not recorded, a graph outage called "no answer", an ending overwritten, a blind answer counted.

## Evals run

None. This stores and counts facts. It does not change what a model is asked.

## Docker/build/smoke checks

Not run. The gate script was run against the live database before the migration: "CANNOT CHECK: relation self_now_sitting does not exist", exit 2, as intended.

## Review findings fixed

- Finding: with the graph down, the row said "no answer written". The test missed it because it raised an error the real reader never lets out.
  - Fix: the reader can raise, and Hub records "could not be checked: graph". The test raises the real error.
  - Evidence: undoing the fix turns the test red.
- Finding: a turn that returned no text left its row unfinished on the in-process path.
  - Fix: it ends as `refused`, `empty_generation`.
  - Evidence: `test_a_turn_that_returns_no_text_ends_its_sitting`.
- Finding: one sitting could be counted as both unfinished and unmarked.
  - Fix: the script also matches on the run id.
  - Evidence: the Postgres test has that case.
- Finding: the list of runs with a failed read could grow.
  - Fix: a run is dropped from it when its answer is handled.
  - Evidence: the test checks the list is empty.
- Finding: a failed read of the cites is stored as `no_independent_cite`.
  - Fix: not here. The cause is older and also sits in orion-durable-runs. Filed as issue #5694.

From Orion's first review (10 questions):

- Finding: with a forgotten grant the script said "unmarked 0".
  - Fix: with no rows it counts from the first `self.now` version. It also asks Postgres whether Hub may write the table, and compares the newest ask with the newest row.
  - Evidence: the Postgres test checks this state before it applies the grant.
- Finding: a run id that could not be used in a graph query was recorded as "no answer written".
  - Fix: it is "could not be checked: graph".
  - Evidence: undoing it turns a test red.
- Finding: Orion could not run the script, because it needs `docker exec`.
  - Fix: it uses the read-only DSN Orion's turns carry, and refuses any other login.
  - Evidence: unit test. Not run from Orion's container yet.
- Finding: nothing proved the grant files.
  - Fix: the Postgres test applies both files and then works as each login.
  - Evidence: taking INSERT or one column out of a grant file turns it red.
- Finding: an open sitting stayed "unfinished (or still running)" for ever, and nothing read the charter hash.
  - Fix: after 48 hours it is "never finished". The script counts how many charter texts the sittings were shown.
  - Evidence: unit tests.
- Not fixed here: Orion is not told in the next sitting what the last one could not see (issue #5702), and nobody is told when the trial stalls (issue #5704). Both need Juniper's yes.

From a second code review, of the fixes for Orion's review (5 findings, all fixed):

- Finding: right after the deploy the script would report a lost row, because `self.now` was last asked before the table existed.
  - Fix: with no rows at all it prints a NOTE, not a PROBLEM. With rows, it waits 10 minutes after the ask, because the ask is written first.
  - Evidence: a unit test with the live ask time.
- Finding: "no whole answer for N days" appeared when all 7 answers were in and only the 14 days were left.
  - Fix: it needs a missing answer.
  - Evidence: a unit test at day 10.
- Finding: a row open for 24 hours can still be running. One real self-inquiry run took 25 hours.
  - Fix: the limit is 48 hours. A later ending still fills in the row.
  - Evidence: a unit test at 26 and 49 hours.
- Finding: when a grant file failed, the Postgres test hid the error and left its schema and roles behind.
  - Fix: it rolls back first.
  - Evidence: with a broken grant file the real error shows and nothing is left.
- Finding: nothing tested that the ask and the row carry the same time, which the lost-row check needs.
  - Fix: the start test compares them.

From Orion's second review (3 questions):

- Finding: if "still stands" does not get through, nothing shows that the mechanism is broken and not Orion's behavior.
  - Fix: it cannot become a false "changed", because Hub compares the texts itself. But a blank answer without the mark was recorded as "no answer written", which is false. It is now `empty_text`. A stored answer that was also marked "still stands" says so, and the script counts those.
  - Evidence: undoing either turns a test red.
- Finding: the script never says the trial is over.
  - Fix: there is no "failed". Juniper decided on 2026-12-22 that the trial keeps running past day 14 (issue #5679). The script now prints that.
  - Evidence: unit test.
- Finding: a stall caused by skipped sittings was explained with older sittings.
  - Fix: the PROBLEM line adds the last skip, its reason and the number of skips.
  - Evidence: unit test, and the Postgres test reads the skip through the script's own query.
- Not changed: a sitting is skipped when any 4 of its 10 sources are unreadable. That is a fixed number and not a majority. The code comment said "half or more" and is corrected.

## Restart required

orion-hub, after the migration and the Hub grant. Each step needs Juniper's yes. In order:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_self_now_sitting_v1.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_self_now_sitting.sql
python3 scripts/check_orion_readonly_blind_live.py
```

Then the normal Hub deploy. The deploy also applies the migration by itself. If Hub restarts before its grant, a sitting that starts in between has no row and does not count.

## Risks / concerns

- Severity: low
- Concern: if the Hub grant is forgotten, every sitting goes unrecorded and only a log line says so.
- Mitigation: the script then says "Hub may not write self_now_sitting" and names the grant file. After the deploy, run it and check for the first row. Until the first sitting it prints a NOTE that no sitting has a row yet.

- Severity: low
- Concern: one source that stays broken stalls the trial.
- Mitigation: intended. The script names the source and says so after 3 days without a whole answer. Somebody still has to run it (issue #5704).

- Severity: low
- Concern: the trial needs an unchanged answer, and none has ever been recorded. Only one `self.now` version exists, so there was nothing to repeat yet.
- Mitigation: written down on issue #5679. The rule is not changed.

## PR link

PR #5695: https://github.com/junebug-junie/Orion-Sapienform/pull/5695
