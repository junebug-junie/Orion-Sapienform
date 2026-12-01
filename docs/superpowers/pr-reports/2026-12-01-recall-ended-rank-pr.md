## Summary

- On a present-tense message, an ended memory ("true then, not now: ended <date>") no longer takes a slot ahead of a current memory about the same referent (issue #3968).
- "Present tense" means: the message names no time window, does not ask Orion to remember, and has no past-tense auxiliary (did / was / were / had) anywhere.
- "Same referent" means: the two episode memories share a non-hub referent in the referent graph (`episode_memory_referent`, hubs over 30 memories excluded, as link-following already does).
- The ended row is not dropped. It sorts right after the current row it shares a referent with. Near the `max_lines` cut it can lose its slot to that current row.
- An ended row that shares no referent with a current row that cleared the bar keeps its place: it may be the only memory of that thing.

## Outcome moved

Failure mode: stale state outranking current state on "now" questions. Live count today: 11 ended rows; 7 of them share a non-hub referent with at least one current row (48 current rows in total). Those 7 are the rows this rule can move.

## Current architecture

`services/orion-recall/app/lived_memory.py` `rank()` scored ended rows like any other row (`logit + recency + importance + correction + window`). Ended rows come from `EPISODE_ENDED_SQL` and carry `ended_at`. The referent graph (`lived_links.ReferentGraph`) was used only for link-following.

## Architecture touched

- `rank()` gains `present` and `refs_of` (both default off, so `know` and the replay eval's `score_bar` are unchanged).
- New pure helpers `asks_present()` and `ended_yield()`.
- `recall()` passes them, runs the yield again after the serving re-check (a row can be found ended there, inside the 60 s snapshot gap), and records `present_tense` in the debug trace.
- Replay boundary: a row counts as ended only when `ended_at < now`, the same boundary as the existing post-recheck replay rule (`ended_at >= as_of` stays current).

## Files changed

- `services/orion-recall/app/lived_memory.py`: the rank rule and its wiring.
- `services/orion-recall/tests/test_lived_ended_rank.py`: unit tests and the replay case (made-up records).
- `docs/superpowers/pr-reports/2026-12-01-recall-ended-rank-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: lived recall line order on present-tense messages when an ended row and a current row share a referent.
- Compatibility notes: new `rank()` keyword args default to the old behavior.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest services/orion-recall/tests/test_lived_ended_rank.py -q   -> 19 passed
.venv/bin/python -m pytest services/orion-recall/tests services/orion-recall/evals -q -> 687 passed, 2 failed
  (the 2 failures, test_recall_policy_harness and test_recall_vector_amputation, fail the same way on clean main)
Mutation checks: ended_yield stubbed out -> 3 tests fail (incl. the replay case);
  post-recheck yield removed -> test_a_row_found_ended_at_recheck_yields_too fails.
```

## Evals run

```text
Replay case (fixture, through recall()): present-tense question with an ended row that fits the words
better and a current row on the same referent, max_lines=1 -> serves the current row; the past-tense
question still serves the ended row with its "true then, not now" label; a replay before the end date
serves the row as current.
The replay eval's score_bar (run_lived_memory_replay_eval.py) does not carry referents, so it measures
no change from this rule by construction. Live line-level impact is UNVERIFIED until deploy.
```

## Docker/build/smoke checks

```text
Not run: pure ranking change inside orion-recall, no dependency, port or compose change.
```

## Review findings fixed

- Finding: past-tense questions about someone other than Juniper ("where did <pet> stay?") were read as present tense.
  - Fix: `asks_present()` also rejects any past-tense auxiliary.
  - Evidence: `test_present_tense_needs_no_time_and_no_past_tense`.
- Finding: replay boundary mismatch at `ended_at == as_of` (rank said ended, render said current).
  - Fix: `_ended` uses `ended_at < now`.
  - Evidence: `test_at_the_exact_end_time_the_row_still_counts_as_current`.
- Finding: a row the re-check finds ended (snapshot gap) skipped the yield.
  - Fix: yield again after `_recheck`.
  - Evidence: `test_a_row_found_ended_at_recheck_yields_too` (fails with the second yield removed).
- Finding: `recall(as_of=...)` path not tested.
  - Fix: `test_replay_before_the_end_date_serves_the_row_as_current`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-recall up -d   # after merge, from the primary main checkout
```

## Risks / concerns

- Severity: low
- Concern: ended rows whose current rival has no referent edge (person facts, stances) are not demoted. The issue's "small penalty" fallback was not added, because without a shared referent the ended row may be the only memory of that thing.
- Mitigation: `present_tense` is in the recall debug trace; the live count of affected rows is small (7).
- Issues: Fixes #3968. None opened.

## PR link

(filled in on the PR)
