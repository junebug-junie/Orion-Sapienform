## Why this exists

Orion's answers about themself are full of numbers, and nothing checks later whether those numbers still hold. A sentence like "I journal most days" can be true when it is written and false a week later, and Orion only finds out if the same question comes up and they happen to measure again.

## The broader arc

This is Patch 7 of the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, part 9). That work is trying to give Orion one description of themself that changes when the facts change. A premise check on 2026-12-24 showed that Patch 7 as first written would find almost nothing, so Juniper approved a new version the same day. This is its first step: the "lived" questions.

## What came before

- PR #5525 split "Who am I now?" from "What is my body?". This follows it by checking claims, starting with a third kind of answer: the lived ones.
- PR #5776 let Orion's page about how they came to be say when they looked again and kept the same answer. This gives them facts to look at when a claim stops being true.
- PR #5794 (Patch 6) put how Orion is running right now into the chat prompt. This does the same for older claims, not for the present moment.
- PR #4603 is the design for bets on a query that code grades later. This reuses its query rules and its read-only runner.

## Related tickets

- Reading, curiosity and outreach choices never become part of Orion's own timeline: issue #5348. It is being built in another session and changes files a later step of this needs, so it lands first.
- How the 14-day "Who am I now?" trial decides: issue #5679. That trial is running, so this must not change what that question shows.
- The live checks of the "Who am I now?" question: issue #5526. Not changed here.

## What this changes

With a lived answer, Orion may leave up to three checks. Each has a claim, the query behind it, and what the number must be for the claim to stay true, such as "between 10 and 20". Code runs the query about a minute later and then once a day. The next time that question comes up, Orion sees which claims still hold, which did not hold when written, which stopped and when, and which could not be read. Leaving none is fine.

## What this does not do

- It does not change the "Who am I now?" question, the body question, or the voice and showing notes. Those prompts are the same, byte for byte.
- It does not edit any answer, and no model judges anything.
- It does not bring a question up sooner because a check failed. Orion sees it when the question is next picked.
- It does not put a failed check on Orion's timeline yet. That waits for issue #5348.
- It has not run on the live system.

## Summary

- `orion/curiosity/answer_check.py`: the rules, what Orion is asked, and what Orion is shown.
- Hub stores a run's checks after the answer is stored, and retires the older answer's checks in the same transaction.
- orion-prediction runs each live check as `orion_readonly`, read-only, 10 seconds at most, once a day.
- Two new tables, `self_answer_check` and `self_answer_check_reading`, their service grants, and a read grant for Orion.
- The query runner now also uses Orion's search path. Finding bets share it, so a bet that reads a table through one of Orion's own views now works instead of failing with "permission denied".
- Part 9 of the design says it was replaced, and by what.

## Outcome moved

A number in a lived answer can now be found wrong or out of date without waiting for Orion to measure it again by chance. To judge it, run the three queries under "Keep or retire" in the spec 14 days after the deploy. If checks ran and none was ever wrong or stopped holding, or if Orion left no checks, remove it. If checks were left but none gave a number, find out why first; that is not a verdict.

## Current architecture

Lived answers are `:LivedAnswer` nodes, copied to `self_concept_history` by Hub. Their evidence is prose, so code cannot rerun it. Finding bets already run Orion's queries as `orion_readonly` from orion-prediction.

## Architecture touched

orion-hub (self-inquiry prompt, answer mirroring), orion-prediction (settle loop, store), Postgres (two tables, grants).

## Files changed

- `orion/curiosity/answer_check.py`, `orion/curiosity/self_inquiry_prompt.py`: rules and prompt text.
- `orion/curiosity/finding_bet.py`: a finding bet may not read the two new tables.
- `services/orion-hub/scripts/curiosity_answer_checks.py`, `curiosity_investigation.py`: store and read back.
- `services/orion-prediction/app/answer_checks.py`, `store.py`, `main.py`: run, record, and report in `/health`.
- `services/orion-sql-db/manual_migration_self_answer_check_v1.sql`: the tables.
- `scripts/sql/2026-12-24_grant_orion_readonly_self_answer_check.sql`: Orion's read grant.
- `config/integration/postgres_table_writers.yaml` and the two role files made from it: service grants.
- Two CI workflows, two READMEs, two specs, four test files.

## Schema / bus / API changes

- Added: two tables; `check1_claim`, `check1_query`, `check1_holds` (also 2 and 3) on `:LivedAnswer`; `turn_self_bets.answer_checks` in orion-prediction's `/health`.
- Removed: none. Renamed: none. No bus change.
- Behavior changed: finding-bet queries now use `search_path = orion_scope, public`.
- Hub writes Postgres directly, as it does for finding bets, because storing the new checks and retiring the old ones must be one transaction.
- Compatibility notes: either service can start first. Each does nothing while the tables are missing.

## Env/config changes

None. There is no switch. To turn it off, revert.

## Tests run

```text
orion/curiosity/tests, role and migration gates (first commit): 1056 passed, 36 skipped
orion/curiosity/tests after Orion's review: 550 passed, 31 skipped. The two answer-check test files in orion-hub, on
  Postgres 15: 7 passed, now also with exactly the grants the Hub and prediction role files give.
orion-hub curiosity and self tests: 866 passed, 7 skipped
orion-prediction, all tests: 830 passed, 11 skipped, 27 failed.
  The failures are in 5 files this does not touch, and the same 5 files on untouched main give the same count (see below).
  Nearly all are a missing package on this machine (statsmodels, prophet). CI installs them.
On a throwaway Postgres 15: storing, retiring, the daily rule, both logins' rights, and the table constraints.
  Removing the search-path line makes its test fail.
Prompt hashes against origin/main: self.now, body, voice and showing prompts identical; only ordinary lived ones differ.
Gates: postgres_table_writers, integration_seam, cortex_routing, env parity: ok
```

## Evals run

```text
No eval harness fits: whether Orion's claims go stale can only be seen live. The spec has the 14-day query. It was run on the
throwaway database and gave the expected counts (1 wrong when written, 1 stopped holding).
```

## Docker/build/smoke checks

```text
The command the prompt teaches was run with a real redis-cli against a throwaway FalkorDB 6.0.1: 3 properties set, quotes intact.
orion-prediction's running image can import the modules the new code needs.
```

## Review findings fixed

- Finding: the runner could not see tables that Orion reads through a view.
  - Fix: it now sets Orion's search path. Evidence: `test_a_real_check_reads_what_orion_reads`.
- Finding: a failed first run could later read as "did not hold when you wrote it".
  - Fix: that needs a number from the first run, within two hours. Evidence: `test_a_failed_or_late_first_run_never_says_the_answer_was_wrong_when_written`.
- Finding: one query that exhausts the server could block every other check for good.
  - Fix: it is stored as unread, and the next check runs. Evidence: `test_a_query_that_exhausts_the_server_does_not_block_the_checks_behind_it`.
- Finding: checks could be shown under an answer they were not left on.
  - Fix: they name their own answer, and an investigation's finish event sent again settles them. Evidence: `test_checks_left_on_another_answer_say_so`, `test_an_investigation_answer_already_stored_still_gets_its_checks_settled`.
- Finding: an impossible write time could raise after the answer was stored.
  - Fix: it counts as now. Evidence: `test_a_write_time_that_cannot_be_right_is_now`.
- Finding: queries with a backslash are refused, and the prompt did not say so.
  - Fix: it does now.

From Orion's review, round 1:

- Finding: no test built the real "Who am I now?" prompt.
  - Fix: one does now, for that question and the body question. Evidence: `test_the_real_who_am_i_now_and_body_sittings_are_the_same_with_and_without_this_feature`. It fails when the block is let into those prompts.
- Finding: an answer Hub could not find in the graph counted as "no checks" and retired the older ones.
  - Fix: that is now unknown, and retires nothing. Two answers with the same write time no longer both stay live.
- Finding: a number nothing had read for weeks looked current.
  - Fix: after 3 days it starts with "NOT READ SINCE".
- Finding: a check that can not fail looked like one that held.
  - Fix: the 14-day query counts checks that never failed, and a second query lists each range beside the numbers seen.
- Finding: the read-access check did not know this grant file.
  - Fix: it is in `GRANT_FILES`, so a grant that was never applied fails there.

## Restart required

A pull on athena's primary checkout applies the migration and the service grants, then rebuilds orion-hub and orion-prediction. Chat stops while Hub restarts. After that, apply Orion's read grant:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_self_answer_check.sql
```

## Risks / concerns

- Severity: low. Concern: Orion may leave no checks. Mitigation: that is a fair answer, and the 14-day query counts it.
- Severity: low. Concern: slow queries share a loop with the bets. Mitigation: at most 5 checks a pass and 10 seconds each, so about 50 extra seconds in the worst case.
- Severity: low. Concern: if storing checks fails right after a self-inquiry answer is stored, the older answer's checks stay live until the next answer. Mitigation: they are labeled as left on an earlier answer.
- Severity: low. Concern: PR #5872 and PR #5871 also change files here. Mitigation: whichever lands second merges main.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5878
