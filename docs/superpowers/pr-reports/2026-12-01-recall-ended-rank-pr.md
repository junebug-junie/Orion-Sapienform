## Summary

- On a present-tense message, an ended memory ("true then, not now: ended <date>") no longer takes a slot ahead of a current memory about the same referent (issue #3968).
- "Present tense" means: any time window the message names reaches today (a window that ended before today is the past), the message does not ask Orion to remember, and the part that asks has no past-tense auxiliary (did / was / were / had). "The part that asks" is each question sentence from its first clause that starts with a question word (else its last clause that starts with an auxiliary), so a past-tense aside ("I was thinking - where is she now?") does not switch the rule off, and a message that asks about both the past and the present ("where did she stay, where is she now?") is not present tense. The window is the one recall serves, read from the whole message, so a past window anywhere switches the rule off and it never runs on a pool the window rules already cut. A message with no "?" is all asking part.
- "Same referent" means: the two episode memories share a non-hub referent in the referent graph (`episode_memory_referent`, hubs over 30 memories excluded, as link-following already does).
- The ended row is not dropped. It sorts right after the current row it shares a referent with. Near the `max_lines` cut it can lose its slot to that current row.
- An ended row that shares no referent with a current row that cleared the bar keeps its place: it may be the only memory of that thing.

## Outcome moved

Failure mode: stale state outranking current state on "now" questions. Live count today: 11 ended rows; 7 of them share a non-hub referent with at least one current row (48 current rows in total). Those 7 are the rows this rule can move.

Replay of 7 days of real turns (2026-12-01, read-only, live reranker, `evals/run_ended_yield_replay_eval.py`): 4343 traces, 3871 searched, 56 turns had an ended row and its current rival in the same rerank pool, 19 had both above the bar, 1 of those 19 was present tense. The rule changed the order or the selected ids of 0 turns. So today it is a guard, not a measured fix: no turn in the last week needed it.

## Current architecture

`services/orion-recall/app/lived_memory.py` `rank()` scored ended rows like any other row (`logit + recency + importance + correction + window`). Ended rows come from `EPISODE_ENDED_SQL` and carry `ended_at`. The referent graph (`lived_links.ReferentGraph`) was used only for link-following.

## Architecture touched

- `rank()` gains `present` and `refs_of` (both default off, so `know` and the replay eval's `score_bar` are unchanged).
- New pure helpers `asks_present()` and `ended_yield()`.
- `recall()` passes them, runs the yield again after the serving re-check (a row can be found ended there, inside the 60 s snapshot gap; ordering only, the slot is not given back), and the persisted trace (`trace_of`) keeps `present_tense` and `ended_yield` = {graph: missing | empty | loaded, moved: ids it put lower}.
- The exact-word fallback (`lexical_fallback`, incl. `degraded_now`) and `know()`'s "above the bar, past the chat cap" list apply the same yield.
- Replay boundary: a row counts as ended only when `ended_at < now`, the same boundary as the existing post-recheck replay rule (`ended_at >= as_of` stays current).

## Files changed

- `services/orion-recall/app/lived_memory.py`: the rank rule and its wiring.
- `services/orion-recall/tests/test_lived_ended_rank.py`: unit tests and the replay case (made-up records).
- `services/orion-recall/evals/run_ended_yield_replay_eval.py`: read-only replay of real turns, counts only.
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
.venv/bin/python -m pytest services/orion-recall/tests/test_lived_ended_rank.py -q   -> 40 passed
.venv/bin/python -m pytest services/orion-recall/tests services/orion-recall/evals -q -> 2 failed, rest passed
  (the 2 failures, test_recall_policy_harness and test_recall_vector_amputation, fail the same way on
  clean main de02b5366: source_gating.vector is 'removed_from_orion_recall', and ImportError
  collect_fragments from app.collectors; tracked in #3569)
Mutation: degraded_now's yield removed -> test_the_degraded_path_yields_and_traces_it fails.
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
no change from this rule by construction.
run_ended_yield_replay_eval.py (7 days, live reranker): rule_changes_selected_ids 0, rule_changes_order 0,
both_clear_bar 19, both_clear_bar_present_tense 1, replay_order_equals_live_injected 51 of 56.
Fixture against the real reranker (once, by hand): the ended row fits 0.89 vs the current row 0.20 on the
present-tense question, so the fixture's "ended row fits better" holds with the real model; max_lines=1
serves the current row, the past-tense question serves the ended row.
The live trace keys are UNVERIFIED until deploy.
```

## Docker/build/smoke checks

```text
Not run: pure ranking change inside orion-recall, no dependency, port or compose change.
```

## Review findings fixed

Orion's first review (11 questions) and a second code review:
- Trace: `present_tense` and `ended_yield` {graph, moved} persisted (Q1, Q10).
- A window reaching today is present; only a time in the asking part counts (Q4, review).
- Past-tense check scoped to the asking part, last question-like clause (Q5, review).
- Same yield in `know()` (only when recall ran it with a loaded graph) and the degraded paths, incl. after `degraded_now`'s re-check (Q8, Q9, review).
- Fake-pool SQL markers pinned to the real queries (Q11).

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

Orion round 3:
- Finding: a relative clause after the question ("where is Biscuit, who was at the sitter?") switched the rule off.
  - Fix: `asking_part()` leaves out a later clause that starts with who/whom/whose/which/that, or with where/when not followed by an auxiliary. "where did she stay, where is she now?" stays off.
  - Evidence: 9 new cases in `test_present_tense_reaches_today_and_asks_in_the_present`. Live 7 days (3813 chat turns with candidates): present-tense turns 2269 -> 2270.
- Finding: `know()`'s extra pass moved rows but did not record them.
  - Fix: it writes into the same `ended_yield.moved` list recall() writes.
  - Evidence: `test_know_orders_its_extra_strong_hits_by_the_same_rule` fails with the fix removed.
- Live split of the 3813 turns (7 days, current code): 2270 present tense; 725 off by a past window; 176 off by a remember-ask; 459 off by a past auxiliary on the no-"?" path; 183 off by a past auxiliary in a "?" question.

## Restart required

```bash
scripts/safe_docker_build.sh orion-recall up -d   # after merge, from the primary main checkout
```

## Risks / concerns

- Severity: low
- Concern: ended rows whose current rival has no referent edge (person facts, stances) are not demoted. The issue's "small penalty" fallback was not added, because without a shared referent the ended row may be the only memory of that thing.
- Mitigation: `present_tense` is in the recall debug trace; the live count of affected rows is small (7).
- Concern: ended rows whose only referent is a hub (3 of 11 live) get no yield. Opened #4135.
- Post-deploy acceptance check: #4148 (verify-live).
- Issues: Fixes #3968. Opened #4135. Commented on #3569 (pre-existing failing tests).

## PR link

(filled in on the PR)
