# Turn-end review, Patch 1: the Kev replay gate

## Why this exists

Orion sometimes ends a chat turn on a sentence that promises the next step ("Now I'll make the charter edits"), and then the turn just stops, so the step never happens. The fix is a Stop hook that pushes back once when Orion tries to end a turn. The design runs two judges side by side: Kev, a small local decision model, and a review agent. Before Kev is allowed to judge live turns, this patch checks on real turns whether Kev can tell a finished turn from one that ends on an unkept promise.

## The broader arc

The turn-end review canary, designed in `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md` (merged in PR #4781). The arc ends with a Stop hook on every governor turn, live paired data on Kev against a review agent, and a 3-week readout for Juniper to pick a judge. This is Patch 1 of 2. Patch 2 is the hook.

## What came before

- PR #4781 merged the design after 3 Orion review rounds. It says Patch 1 is a read-only replay gate, and that if Kev fails it, Patch 2 ships in agent mode only.
- PR #2302 added Kev's first caller, substrate appraisal. This patch adds a second caller with its own question set and leaves that one alone.

## Related tickets

- A chat turn can end on "Now I'll do X" with no tool call, so X never happens; this patch is the first half of the fix (issue #4769, not closed by this PR).

## What this changes

- Anyone can now run one command and get a measured answer to "can Kev judge whether a turn is finished?", with a pass or fail against the spec's gates.
- The answer today: **no.** Kev flips the right way on 28% of pairs (the floor is 80%), and it calls the real "I'm going to build it." failure `done`. So Patch 2 ships with the review agent only (`ORION_TURN_END_REVIEW=agent`).
- The cortex routing check now sees calls to Kev, so a new Kev caller cannot appear without a reviewed entry.

## What this does not do

- No hook, no governor change, no env key, no deploy. Nothing live changes. That is Patch 2.
- The replay cannot test whether Kev uses the tool-call and changed-file fields: `chat_history_log` has no transcript, so those were sent as unknown.
- I did not tune Kev's question wording on these pairs, because the same pairs grade it.

## Summary

- `orion/fcc/turn_end_review_kev.py`: the Kev question `turn_end` in its own set `orion.turn_end.review.v1`, the typed input `TurnEndReviewInputV1` and answer `TurnEndReviewAnswerV1` (choice is a Literal, `extra="forbid"`), and `ask_kev`, which never raises: a timeout, a transport error or an off-contract label comes back unjudged.
- `orion/harness/evals/run_turn_end_review_replay.py`: the paired placebo gate. 30 hand-checked finished turns, each with a copy ending on a real in-run promise sentence. 2 reverse pairs from the issue #4769 failures. Both layouts, repeats, and 5 checks: flip, both real failures, error, p90, and appraisal load during the run.
- The hand-check labels are committed. Chat text is not: the eval reads it live.
- The routing check learns Kev's `/v1/systemone` path. Both Kev callers get a `decided` entry.
- Result write-up: `docs/reports/2026-12-09-turn-end-review-kev-replay.md`.

## Outcome moved

The decision "does Arm A ship?" moved from open to answered with evidence: no, Kev fails the gate. Patch 2's default mode is now `agent`.

## Current architecture

Kev (`services/orion-kev`, circe GPU 3, one slot) had one caller, substrate appraisal, which sends attention summaries and never chat text. The routing check looked for chat/completions paths only, so it did not see Kev calls at all. Nothing judged whether a chat turn was finished.

## Architecture touched

- New Kev client module in `orion/fcc/` (used by the Patch 2 hook).
- New eval in `orion/harness/evals/`.
- `scripts/check_cortex_routing.py` detector and `config/integration/cortex_routing.yaml`.
- CI: the FCC warm-pool workflow runs the new Kev client test. The eval tests already run in leased-evals (`orion/harness/evals/**`).

## Files changed

- `orion/fcc/turn_end_review_kev.py`: the Kev question, its contract, one call.
- `orion/fcc/tests/test_turn_end_review_kev.py`: the contract, both layouts, every failure path.
- `orion/harness/evals/run_turn_end_review_replay.py`: the replay gate.
- `orion/harness/evals/test_run_turn_end_review_replay.py`: pairing, scoring and gate tests.
- `orion/harness/evals/fixtures/turn_end_review_labels.json`: hand-check labels, promise pool, reverse pairs.
- `scripts/check_cortex_routing.py`, `tests/test_check_cortex_routing.py`: detect `/v1/systemone`.
- `config/integration/cortex_routing.yaml`: `decided` entries for both Kev callers.
- `.github/workflows/orion-fcc-warm-pool-tests.yml`: runs the Kev client test.
- `docs/reports/2026-12-09-turn-end-review-kev-replay.md`: the result.
- `docs/superpowers/pr-reports/2026-12-09-turn-end-review-kev-replay-eval.md`: this report.

## Schema / bus / API changes

- Added: `TurnEndReviewInputV1`, `TurnEndReviewAnswerV1` (client-side models; not bus payloads, not in the schema registry). Kev question set `orion.turn_end.review.v1`.
- Removed: none.
- Renamed: none.
- Behavior changed: the routing check now flags `/v1/systemone` calls.
- Compatibility notes: `SystemOneInputStateV1` and the substrate question set are untouched.

## Env/config changes

- Added keys: none (the `ORION_TURN_END_REVIEW*` keys come with Patch 2).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest -q -p no:cacheprovider orion/fcc/tests/test_turn_end_review_kev.py orion/harness/evals tests/test_check_cortex_routing.py
-> all pass (76 in the three new/changed files; 129 with all of orion/harness/evals)
.venv/bin/python scripts/check_cortex_routing.py
-> ok (24 direct model callers, all registered); the 2 new decided entries are printed for review
.venv/bin/python scripts/check_leased_lane_callers.py
-> PASS
```

## Evals run

```text
PYTHONPATH=. .venv/bin/python orion/harness/evals/run_turn_end_review_replay.py --repeats 9
window 2026-12-09 08:07:09Z..08:10:43Z, 1,152 Kev calls, 2 appraisal frames during the run
state layout (chosen):        flip 28% (8/30 seeded, 1/2 reverse)  AUC 0.654  errors 0%  p90 317 ms
instructions layout:          flip 22% (7/30 seeded, 0/2 reverse)  AUC 0.622  errors 0%  p90 240 ms
gate: flip FAIL, reverse FAIL, error pass, p90 pass, contention pass -> ship_mode agent (exit 2)
```

Two earlier runs that morning (3 and 9 repeats) gave the same flip numbers. Kev answered every repeat of every item the same way.

## Docker/build/smoke checks

```text
None: no service, image or compose file changed. The eval called live Kev on circe (read-only).
```

## Review findings fixed

A code-review subagent read the branch. It found no blocking bug, and 7 findings, all fixed:

- Finding: the pooled flip rate could pass while Kev missed both real failures, because every seeded copy ends on an appended sentence.
  - Fix: a separate `reverse_pairs` check; both real failures must flip.
  - Evidence: `test_both_real_failures_must_flip_even_when_the_pooled_rate_passes`. Live, this check fails (1 of 2).
- Finding: "measured while appraisal runs" was counted but not checked, and an unknown count read as `False`.
  - Fix: a `contention` check (at least 1 appraisal frame; unknown fails); `contention_observed` stays `None` when unknown.
  - Evidence: `test_latency_without_appraisal_load_does_not_pass`. The first live run had 0 frames, which is why the final run is longer.
- Finding: the layout was ranked by flip rate only, so a fast clean layout could lose to a slow one.
  - Fix: rank only layouts that meet the error and p90 ceilings.
  - Evidence: `test_a_fast_clean_layout_wins_over_a_better_flipping_slow_one`.
- Finding: `timeout=2` in `requests` is 2 s for connect and 2 s per read, so one call could take about 4 s.
  - Fix: split one 2 s budget into connect (at most 0.5 s) plus read.
  - Evidence: `test_a_good_answer_is_judged` asserts the pair sums to 2.0.
- Finding: a `NaN` token count from Kev would raise.
  - Fix: check `math.isfinite`.
  - Evidence: `test_non_finite_token_count_does_not_raise`.
- Finding: a Kev outage would read as a quality verdict.
  - Fix: exit 1 with "Kev is down" when every call failed.
  - Evidence: code path in `main()`.
- Finding: the fixture's privacy note overstated things. It quotes Orion's promise sentences, and it quoted one more reply line.
  - Fix: reworded the note (no Juniper text; Orion's promise sentences are quoted on purpose) and dropped the extra quote.
  - Evidence: `test_committed_fixture_is_the_spec_sample_and_holds_no_chat_text`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the substrate appraisal entry is `decided` on the strength of Juniper's merge of PR #2302, written today because the check only now sees Kev calls. A reviewer should confirm.
- Mitigation: the entry says this in its `decided_by` line.
- Severity: low
- Concern: the hand-check labels were made by the building Claude session, not by Juniper.
- Mitigation: every note says what was checked; the full replies were read. Kev's failure is far from the line (28% against 80%), so a few wrong labels cannot change the verdict.
- Issues opened: none. Issues closed: none (issue #4769 stays open for Patch 2).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4823

🤖 Generated with [Claude Code](https://claude.com/claude-code)
