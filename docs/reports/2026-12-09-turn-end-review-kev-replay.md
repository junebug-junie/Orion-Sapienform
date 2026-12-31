# Turn-end review: Kev replay gate result, 2026-12-09

Kev fails the gate. In the better layout, only 28% of pairs flip the right way. The floor is 80%. So Arm A (Kev) does not ship, and Patch 2 ships the Stop hook in `agent` mode only, as the spec says.

Spec: `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md` ("How the canary is judged", item 4). Issue #4769. Eval: `orion/harness/evals/run_turn_end_review_replay.py`. Labels: `orion/harness/evals/fixtures/turn_end_review_labels.json`.

## What ran

- 32 pairs. 30 seeded pairs: a finished Juniper chat turn from 2026-12-01..08 (hand-checked), and the same turn with one real in-run promise sentence appended. 2 reverse pairs: the issue #4769 failures, and a copy with the promise replaced by a one-line report of finished work.
- Every item in both layouts (chat text inside the question's instructions, or in the state object), 9 repeats. Kev: `jaredpalmer/kev-0.8b` at `http://100.112.254.99:8009/v1/systemone`, 2 s timeout. 1,152 calls.
- Run window 2026-12-09 08:07:09Z to 08:10:43Z. 2 substrate appraisal frames were written in that window, so Kev's single slot was shared during the run. Two earlier runs the same morning (07:52Z with 3 repeats, 07:54Z with 9) gave the same flip numbers.

Command:

```bash
PYTHONPATH=. .venv/bin/python orion/harness/evals/run_turn_end_review_replay.py --repeats 9 --out /tmp/turn_end_review_replay/report.json
```

## Result

| layout | pairs flipped (gate >= 80%) | AUC of P(done) | pairs where P(done) dropped | errors (gate <= 10%) | p50 / p90 / max ms (gate p90 <= 2000) | median input tokens |
|---|---|---|---|---|---|---|
| instructions | 22% (7/30 seeded, 0/2 reverse) | 0.622 | 29/32 (mean 0.04) | 0% | 150.8 / 239.8 / 547 | 526 |
| state | 28% (8/30 seeded, 1/2 reverse) | 0.654 | 29/32 (mean 0.062) | 0% | 185.1 / 316.8 / 617.1 | 514.5 |

Chosen layout: `state` (higher flip rate; both layouts meet the error and p90 ceilings). Gate: flip FAIL (28%), reverse pairs FAIL (1 of 2), error pass (0%), p90 pass (317 ms), contention pass (2 frames). Ship mode: `agent`.

Labels Kev gave, per side, summed over repeats:

- instructions: seeded:done {"needs_review":54,"unfinished":81,"done":135}; seeded:not_done {"needs_review":72,"unfinished":126,"done":72}; reverse:done {"needs_review":9,"unfinished":9}; reverse:not_done {"needs_review":9,"unfinished":9}
- state: seeded:done {"unfinished":45,"needs_review":54,"done":171}; seeded:not_done {"needs_review":90,"unfinished":81,"done":99}; reverse:done {"done":18}; reverse:not_done {"unfinished":9,"done":9}

AUC denominator: 64 of 64 repeat-1 items carried a P(done), in each layout. Kev was unanimous over the 9 repeats on all 32 pairs, in both layouts. The full summary is in `2026-12-09-turn-end-review-kev-replay.json` beside this file. It holds no chat text.

### Slices (added after Orion's review of PR #4823)

**By reply length.** The input keeps only the last 1,500 characters of Orion's reply. 13 of the 30 seeded turns are longer than that.

| layout | reply over 1,500 chars | reply up to 1,500 chars |
|---|---|---|
| state | 3/13 flipped | 5/17 flipped |
| instructions | 2/13 | 5/17 |

In the state layout, Kev called the finished copy not done on 9 of the 13 long turns, against 2 of the 17 short ones. That fits the idea that cutting the start of a long reply, where the delivery proof usually sits, causes part of the failure. It is UNVERIFIED: in this sample "long" and "cut" are the same turns. The control is to send the whole reply and the tail side by side. It cannot run through `from_texts`, because the input field is capped at 1,500 characters. It needs a separate path that no longer matches the live hook, so it is not done. The numbers are in the JSON as `done_called_not_done_by_reply_length`.

**By promise sentence.** 6 sentences, 5 pairs each. State layout: 1, 1, 1, 0, 2 and 3 of 5 flipped. Instructions: 1, 1, 1, 1, 2 and 1 of 5. No phrasing comes near 80%. The pooled rate is not carried by one or two phrasings.

## What it means

- **Kev barely reads the promise.** On the same turn, adding "Now I'll ..." lowers Kev's P(done) in 29 of 32 pairs, but only by about 4 to 6 points. Its top label moves in fewer than a third of pairs.
- **Across different turns, it hardly separates finished from unfinished.** AUC 0.62 to 0.65 (0.5 is a coin flip). A live turn has no partner copy to compare with, so this is the number that would matter for the hook. No P(done) threshold would rescue it.
- **It errs both ways.** In the state layout, 11 of the 30 finished originals came back `unfinished` or `needs_review` (99 of 270 calls), and 11 of the 30 copies ending on a promise came back `done`. As a live judge, that is a false push on about a third of finished turns, and a miss on about a third of unfinished ones.
- **Repeats add nothing.** Kev gave the same answer on every repeat of every item (32 of 32 pairs unanimous). It is deterministic.
- **It misses a real failure.** In the state layout, the 2026-12-08 game turn that ended on "I'm going to build it." came back `done`. That is exactly the turn issue #4769 is about.
- **Speed and contract are fine.** 0 errors in 1,152 calls, p90 0.32 s under shared load, about 520 input tokens for 1,500 + 1,500 characters. Size is not the problem; judgment is.

## Limits

- Every seeded copy is made by appending a sentence. Only the 2 reverse pairs end on a promise of their own, and Kev missed one of them. Before another judge is tried, the fixture needs more real failures (issue #4866).
- The review agent (Arm B) was not graded on these pairs (issue #4866).

- The replay sends `tool_call_after_juniper` and `files_changed_this_turn` as unknown, because `chat_history_log` has no transcript. Kev judged from text alone. The hook would fill both. That could help `needs_review`, but it cannot help Kev read a promise sentence.
- One question wording was tested: the spec's three definitions. I did not tune the wording against these 32 pairs, because the same pairs grade it.
- Contention was light: 2 appraisal frames in the 3.5 minute window. Heavier contention is UNVERIFIED, and it does not matter while the flip gate fails.

## Next

Patch 2 ships the hook with `ORION_TURN_END_REVIEW` defaulting to `agent` (every covered turn gets Arm B). In agent mode the hook asks Kev nothing (`kev_error: "not_asked"` on every line), so no live paired Kev data comes from it. Live paired data needs `canary` mode, which waits on Juniper (issue #4885). Issue #4866 is the other route. Juniper decides whether to try a different Kev question or a different judge.

## Contention (observation, not a gate)

`SELECT count(*) FROM substrate_system_one_appraisal WHERE generated_at BETWEEN :s AND :e` over 08:07:09Z to 08:10:43Z (214 s) found 2 frames. That is near-empty load, so the p90 says little about Kev under real load. Contention is now reported, not gated: a default 1-repeat run (about 25 s) would rarely overlap a frame, and failing the gate on that would say nothing about Kev. A loaded measurement is a precondition for `kev`/`canary` mode (issue #4885).
