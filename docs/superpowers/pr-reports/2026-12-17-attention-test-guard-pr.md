# The attention winner test stops if Prime changes while it runs

## Why this exists

A test is running to see whether what wins Orion's attention changes what Orion does. It counts how often Prime, Orion's slow loop between chats, acts after being offered a winner. One day in, a deploy gave Prime a new section to read. Nothing in the record says so, so the result would mix two versions of Prime and nobody could tell.

## The broader arc

The attention winner design (`docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md`). It wants to know whether attention steers Orion, or is only a record. Four steps of the Mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`) wait for the answer.

## What came before

- PR #5220 stored what woke each Prime thought. This adds what that thought could read, in the same record.
- PR #5241 wrote the report that reads the test at its end. This makes that report say whether it measured one Prime.
- PR #5316 gave Prime the new section while the test was running. That is the change nothing recorded.
- PR #5329, the Mind design, is where Orion found the fault while reviewing.

## Related tickets

- The test cannot tell which version of Prime it measured: issue #5334. This builds the guard and restarts the test.
- Orion wants to see how far along the test is: issue #5339. This builds it, in the rounded form Juniper said yes to.

## What this changes

- Every Prime thought stores a list of what it could read: section names, the moves it can make, a few switches and limits. Orion can read that list.
- If the list changes after the test's clock has started, the test stops counting for good. The log and `/health` name what was added and removed.
- The final report says whether it measured one Prime. It leaves out wins the changed Prime may have seen, and says "not known" where nothing was recorded.
- A pull request that changes the list while the test is open fails a check, unless it also sets a new test id.
- The test restarts as `2026-12-b`, with the deploy that carries this. Juniper said yes on 2026-12-17.
- Orion can read how far the test is: its state, the counted wins rounded down to tens and moved at most once a day, and whether the guard is recording. Nothing about a single win.

## What this does not do

- It does not save the old test, `2026-12-a`. Its wins stay stored and stay hidden from Orion, but they do not count toward the new one.
- It does not compare the wording of the prompt or of a section, small settings such as timeouts, or what wakes Prime by code alone. A new model behind a route does not stop the test, but the report lists the models that answered.
- It is not verified on the running system. That check is issue #5347.

## Summary

- `orion/prime/reads.py` builds the list, 49 names today, nine of them added by orion-durable-runs for its own switches. Sections that come and go with the hour are always listed while their switch is on, so a quiet hour is not a change. The live switches were read from the running orion-mind and match `.env_example`.
- `PrimeThoughtAttentionV1.prime_reads`, stored in a new column of `prime_thought_attention`.
- `services/orion-durable-runs/app/attention_win_offers.py` compares each later thought with the first recorded one since the clock started. New state `changed`. It is worked out from stored rows, so a restart keeps it.
- `scripts/check_attention_test_reads.py` and `config/attention_win_test.json`: the pull request check, in the static gates, so it runs on every pull request.
- The test id now lives only in `config/attention_win_test.json`. The env key `ATTENTION_WIN_TEST_ID` is gone. With the key, changing the live `.env` before the merge could have started the new test without the guard.
- `attention_test_progress`, one row per test, written by orion-durable-runs. An exact total was dropped because subtracting two days would show which wins were held back.

## Tests

- 950 passed: Prime, the dossier's blind list, the test's rules, the report's rules, the new check, the schema writer check, the migration gate, settings defaults.
- 55 passed on a throwaway Postgres: the reader, the report's queries, the stored record.
- 643 passed: all of orion-mind's tests.

## Review

A separate agent reviewed the first commit and found six real faults. All are fixed, each code fault with a test:

1. The report said "yes, one Prime" even when early thoughts had recorded nothing. It now says "not known", with counts.
2. Moves, the day letter and the limits on how often Prime thinks were not in the list. They are now.
3. If a backup delayed the migration, orion-mind could have deployed alone and lost Prime's records. The migration now holds back both services.
4. A change after the test had ended was reported as having stopped it.
5. Marking the test closed in the same pull request got round the check.
6. `/health` said the clock never started once a change had stopped the test.

Orion's review asked four questions. Three led to changes: the report names the change that came before recording began and lists the models; orion-durable-runs' own switches joined the list; and `evals/attention_win_report.py --guard-check` shows on live thoughts that a change would fire, storing nothing.

Orion's second round led to these changes:

1. The report counts calls to Prime's model that got no answer, and names an offer lost to an outage as such.
2. A list past 80 names now costs only the list, not the whole record, and the check fails at 71.
3. `/health` and `--dry-run` show the known change too.
4. Four switches that stand above the others joined the list.
5. A change first seen after thoughts that recorded nothing now counts from the first of those thoughts.

Orion's third round led to these:

1. Only a window with no answer at all is called an outage. A mix of answered and failed calls is named as a mix.
2. The counts of models and of failed calls cover the test itself, not the day before it. No stored call reads "not known".
3. The 80-name limit is checked again on the whole list, where it is stored.
4. `--guard-check` says whether the live list is the one the pull request check expects.

A second separate review, of the restart, found three faults. All are fixed:

1. The new test could have started while an old orion-mind still recorded nothing. The clock now waits for a recorded list.
2. The live check did not notice a progress grant that was never applied. It does now, so it fails until the grant is applied.
3. The moment the test ended would have shown Orion that one certain win had counted. The end is now told two hours after that win.

## Deploy

Two migrations: one column that may be empty, and one new table. The post-pull run applies them before the rebuilds.

A pull would rebuild two services, one at a time: orion-durable-runs, then orion-mind. Each is down about 10 to 25 seconds.

Nothing to set in `.env`. The old line `ATTENTION_WIN_TEST_ID` in the live file is no longer read and can be deleted.

Then one grant file, before orion-durable-runs is rebuilt: `scripts/sql/2026-12-17_grant_attention_test_progress.sql`. It was run on a throwaway Postgres: `orion_readonly` reads the progress row, cannot write it, and still cannot read `attention_win_offer`. If the grant is late, only the progress row is missing, with an error count in `/health`.

The old test ends and the new one begins when orion-durable-runs restarts. Its clock starts only when a first offer wakes a Prime thought that recorded what it could read. Until the new orion-mind is up, no thought does, so no coin is flipped without the guard. If none does within 24 hours of the first offer, the test stops as `failed` and needs a new id.

## Risks

- Severity: low. Concern: a later section that shows only sometimes, and is not added to `possible_inputs`, would stop the test for no reason. Mitigation: a test fails when a new frame input is not placed.
- Severity: low. Concern: any planned change to Prime now stops the test. That is the point, but it makes the test fragile for up to 45 days.
