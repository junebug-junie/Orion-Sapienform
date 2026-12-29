# A long conversation is split, not lost

## Why this exists

A long conversation can be lost to Orion's memory. The conversation of 2026-12-27 to 12-28 had 29 turns, 14 of them Juniper's. All three runs that should have turned it into memories failed, and no automatic tries are left. The model writes one answer for the whole conversation, that answer hit its limit of 8,192 tokens, and every retry sent the same conversation again.

## The broader arc

Episode memory: each closed conversation becomes memories in Orion's own voice (`docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md`, stage 1). That design wants no closed conversation to be left out without a sign.

## What came before

- The 2026-10-31 change (`docs/superpowers/pr-reports/2026-10-31-broken-json-output-cap-and-distill-budget-pr.md`) raised the limit from 4,096 to 8,192 after another conversation was cut. This one stops relying on a bigger limit.

## Related tickets

No related tickets. Searched the open issues for the cut-answer error and for episode distilling.

## What this changes

When an answer is cut, the conversation is split in two between turns, and each half is asked about on its own. A half that is still too long is split again. Finished parts are kept, so a later try asks only for what is missing.

## What this does not do

- It does not bring back the lost conversation by itself. After the deploy it can be run again with one command (see "Restart required"), with Juniper's yes.
- One single turn that is too long on its own still fails, with the same named error as before.
- A part does not see the rest of the conversation, so a memory that needs both halves can be missed.
- It is not verified on the running system.

## Summary

- `services/orion-durable-runs/app/episode_distill_graph.py`: the distill step loops over parts (`distill_parts` in the run's checkpoint). A cut splits a part and costs no attempt. A failure, a timeout or a lost GPU hold keeps the finished parts.
- `orion/memory/episode/distill.py`: `split_point` picks the turn boundary that leaves the halves closest in length. `merge_answers` joins the parts into one answer.
- `services/orion-durable-runs/app/runner.py`: the cut is raised as `AnswerCutAtMaxTokens`, a kind of `RuntimeError`, with the same text.
- Turn labels stay the conversation's own, so the check of every quote against the full text works as before. The prompt is unchanged, so its version is too.

## Outcome moved

Before: a cut answer meant 0 memories from that conversation, however often it was tried. After, in tests: an 8-turn conversation that only fits 2 turns per answer gives all 8 memories in one attempt.

## Schema / bus / API changes

New route on orion-durable-runs: `POST /memory/episodes/<episode_id>/distill-again` submits one closed conversation again after its automatic runs are used up. It refuses one that was already distilled or still has a run going. It has no login, the same as `POST /runs` beside it.

No table or bus change. The run's checkpoint gains `distill_parts`, `distill_split_at` and `distill_cut_answers`. The finish detail (`substrate_durable_run_state.detail`, which Orion can read) gains `parts`, `split_at` and `cut_answers` when the conversation was split. A split run that fails says the same, plus `parts_answered` and `turns_unanswered`.

## Env/config changes

None. `MEMORY_EPISODE_DISTILL_MAX_TOKENS` stays 8192 and now applies to each call.

## Tests run

- orion-durable-runs, whole suite: 1961 passed, 638 skipped, 14 warnings in 135.91s (0:02:15). Most skipped ones need a Postgres; GitHub runs them.
- `orion/memory/episode` and `orion/memory/referents`: 526 passed, 55 skipped in 5.66s.
- With splitting switched off by hand, the new split and resume tests fail.
- `tests/test_episode_distill_postgres.py`, `tests/test_episode_distill_graph.py` and `tests/test_admission_runtime_postgres.py` on a throwaway Postgres: passed. The new ones resume a split conversation with a new graph and a new saver, and read a failed split run's row back from the store.
- `tests/test_episode_distill_reconcile.py` on the same Postgres: a conversation with three failed runs is run again by hand, and the refusals hold.
- Not run: a real model on the lost conversation.

## Review findings fixed

- Finding: all parts share one 600 s budget, so a very long conversation could use up its 4 attempts while still getting parts done, and then lose them.
  - Fix: an attempt that split or answered a part is not counted. The number of such attempts is bounded by the number of turns.
  - Evidence: `test_an_attempt_that_got_parts_done_is_not_counted_against_the_run`, and `test_a_part_that_never_answers_still_ends_the_run`.
- Finding: a later part could name the same thing by another key.
  - Fix: it is shown the keys the earlier parts used.
- Finding: cut answers left no trace in the finish event.
  - Fix: `cut_answers` is reported. Their tokens are still in no total, because the gateway reports none for a refused answer.
- Finding: a cut answer with no text was named as empty and retried whole.
  - Fix: it is now named as cut.
- Finding: only one kind of failure was tested between parts.
  - Fix: a timeout, a lost hold and a recalled hold are tested too.
- Finding (CI): the new error type was imported from this service's own code, which broke `orion-lapilli-host`'s test of the same call.
  - Fix: it lives in `orion/cognition/model_output.py`.
  - Evidence: `services/orion-lapilli-host/tests`: 242 passed, 8 skipped.
- Not fixed: a question raised in one part and answered in a later one can still be kept as open. That needs a prompt change with its own check.

## Restart required

orion-durable-runs only. An earlier restart of it took about 9 to 17 minutes. No migration and no grant.

Then, to run the lost conversation again:

```bash
curl -sS -X POST http://127.0.0.1:8124/memory/episodes/cc382c57-fcad-47d5-9e7e-d2f8b79db30b/distill-again
```

## Risks

- Low: a split conversation holds the GPU for several calls in a row. Each attempt keeps its limit of `MEMORY_EPISODE_DISTILL_TIMEOUT_SEC` (600 s), and finished parts carry over.
- Low: nothing caps how many calls one conversation can take, apart from the 20-hour deadline. The worst case is about two calls per turn. Each attempt gives the GPU back after at most 600 s.
- Low: two halves can each state the same fact in different words. Exact repeats are dropped, others are not. The supersede check skips pairs from one conversation.
- Low: a worker that stops in the middle of an attempt loses the parts answered in that attempt. Parts from earlier attempts are kept.
- Medium: nothing measures whether the memories of a split conversation still fit together. `coverage` can not show it. The first split conversation needs to be read by a person or by Orion.
