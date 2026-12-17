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

- The test cannot tell which version of Prime it measured: issue #5334. This builds the guard. The issue stays open until the test is restarted.
- Orion wants to see how far along the test is: issue #5339. Not in this pull request; it ships with the restart.

## What this changes

- Every Prime thought stores a list of what it could read: section names, the moves it can make, a few switches and limits. Orion can read that list.
- If the list changes after the test's clock has started, the test stops counting for good. The log and `/health` name what was added and removed.
- The final report says whether it measured one Prime. It leaves out wins the changed Prime may have seen, and says "not known" where nothing was recorded.
- A pull request that changes the list while the test is open fails a check, unless it also sets a new test id.

## What this does not do

- It does not restart the test. That needs a new test id and Juniper's yes.
- It does not repair the running test, `2026-12-a`. Its thoughts before this deploy have no list, and the change on 2026-12-17 04:58 UTC stays mixed in. The report names that change and says "No" to one Prime.
- It does not compare the wording of the prompt or of a section, small settings such as timeouts, or what wakes Prime by code alone. A new model behind a route does not stop the test, but the report lists the models that answered.
- It is not verified on the running system. That check is issue #5347.

## Summary

- `orion/prime/reads.py` builds the list, 49 names today, nine of them added by orion-durable-runs for its own switches. Sections that come and go with the hour are always listed while their switch is on, so a quiet hour is not a change. The live switches were read from the running orion-mind and match `.env_example`.
- `PrimeThoughtAttentionV1.prime_reads`, stored in a new column of `prime_thought_attention`.
- `services/orion-durable-runs/app/attention_win_offers.py` compares each later thought with the first recorded one since the clock started. New state `changed`. It is worked out from stored rows, so a restart keeps it.
- `scripts/check_attention_test_reads.py` and `config/attention_win_test.json`: the pull request check, in the static gates, so it runs on every pull request.

## Tests

- 873 passed: Prime, the test's rules, the report's rules, the new check, the schema writer check, the migration gate, settings defaults.
- 51 passed on a throwaway Postgres: the reader, the report's queries, the stored record.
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

## Deploy

The migration adds one column that may be empty. The post-pull run applies it before the rebuilds. No new grant is needed.

A pull would rebuild two services, one at a time: orion-durable-runs, then orion-mind. Each is down about 10 to 25 seconds.

Nothing new to set in `.env`.

## Risks

- Severity: low. Concern: a later section that shows only sometimes, and is not added to `possible_inputs`, would stop the test for no reason. Mitigation: a test fails when a new frame input is not placed.
- Severity: low. Concern: any planned change to Prime now stops the test. That is the point, but it makes the test fragile for up to 45 days.
