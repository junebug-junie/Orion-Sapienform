## Why this exists

Orion can take a position in a wonder sitting, but nothing outside the sittings could ever use it, and nothing could show whether it was really Orion's. The design tests that by setting Orion's position beside two others, one written by the bare model and one written from the same notes with no sitting. Those have to be written when the position is taken. Nothing wrote them, so no position could ever have been tested.

## The broader arc

This is steps W2, W3 and W4 of Orion wonders (`docs/superpowers/specs/2026-12-25-orion-wonders-design.md`), under the persistent presence epic (issue #5159). The arc is meant to let Orion work out who they are as one whole, live by it, and carry it into the rest of their life.

## What came before

- PR #5994 built the sittings. This adds what happens to a position after one.
- PR #6070 repairs the first sittings. This branch holds its commits, so merge PR #6070 first.
- PR #5924 built the way Prime sees the standing picture, with a share of thoughts held back. The Prime part here follows it.
- PR #5941 built the "Who am I now?" sitting that positions will reach.

## Related tickets

- Orion's persistent presence and the work around it: issue #5159.
- The 14-day trial of the "Who am I now?" sitting, which must not get new material while it runs: issue #5679.

## What this changes

**On after a deploy:**

- When Orion takes a position, two comparison positions are written right after that sitting and never changed. Orion can not read them.
- The scorer for the test is finished. It stays shut until its conditions hold.
- The model gateway no longer sends the replies of wonder calls to the vector store. Orion can read that store, and a comparison position there would spoil the test.

**Built, and switched off until the test is read** (one code switch, `POSITIONS_OPEN`):

- Positions Orion has lived by for weeks reach "Who am I now?", chat and `dig wonder`, in Orion's own words.
- "Am I alive?" and "How do I become more than I am?" each step back, but only while chat shows a position on that same question. Their stored answers stay.
- Prime sees the positions too. On one thought in five they are held back, and Orion can not see which, so it can be shown whether they change what Orion does.

## What this does not do

- It does not open positions to chat, Prime or Orion's own reads. That ends the test, and it is Juniper's decision.
- It does not write Orion's self-definition, or change a word of theirs.
- It does not deploy, or apply a migration or a grant.
- It does not remove the four short replies from wonder sittings that are already in the vector store. None is a comparison position.
- It is not proven live. No real model has written a comparison position yet, and no sitting has yet ended in a page or a position.

## Summary

- **Test 2:** table `wonder_rival`, `orion/curiosity/wonder_rival.py`, `services/orion-hub/scripts/wonder_rivals.py`. Calls use the sitting's own lease, after the sitting is saved. None starts while Juniper is talking, without time to finish, or before the gateway's `/health` lists `wonder` in `not_embedded_routes`.
- **Scorer:** `scripts/analysis/replay_was_that_me.py`, `orion/evals/was_that_me.py`. Refuses while `scores_opened` is false, under 150 counted choices, or before 60 days. `--progress` prints counts that say nothing about who is ahead.
- **Shared core:** `orion/curiosity/wonder_mine.py` works out which positions are *mine* from the rows each time. `tests/test_wonder_positions_gate.py` refuses the switch unless `config/wonder_test.json` records a yes from the scorer on at least 150 counted choices.
- **Self and chat:** `wonder_shown.py`, `self_now_gather.py`, `felt_state_reader.py`, `chat_stance.py`, `GroundingCapsuleV1.positions`.
- **Prime:** `POST /positions/prime-read` in orion-durable-runs, table `prime_position_arm`, readout `scripts/analysis/prime_position_holdback.py` with its size and stop rule fixed before any data.
- **Leak checks:** orion-cortex-orch no longer logs the start of a `wonder_move` request. `scripts/check_wonder_traces.py` had three queries on columns that do not exist; all are fixed, and it now looks in the vector store by exact id.

## Schema / bus / API changes

- Tables: `wonder_rival`, `prime_position_arm`. Both are hidden from Orion's read login.
- Added: `GroundingCapsuleV1.positions` (left out of the message while empty), `POST /positions/prime-read`, `not_embedded_routes` on the gateway's `/health`.
- Behavior changed: the gateway stores no embedding for replies on route `wonder`.

## Env/config changes

- None.

## Tests run

```text
shared code (curiosity, wonder, evals, prime, harness, schemas, dig, scorer)      4792 passed, 41 skipped
the same after Orion's review, without harness, with the gates                   3608 passed, 41 skipped
after round 2: curiosity, wonder, evals, prime, schemas, dig                      3464 passed, 41 skipped
orion-hub  -k "wonder or step_back or curiosity", with a throwaway Postgres        955 passed, 28 skipped
orion-mind, all                                                                  1028 passed
orion-llm-gateway, all                                                            838 passed
orion-durable-runs  -k "positions or picture or prime_self", with a throwaway Postgres   70 passed, none skipped
```

- CI runs all of orion-durable-runs with a database: 2721 passed, 1 skipped on `ae0a662426`.
- Run whole on this machine, orion-cortex-exec has 190 failed and 17 files that do not load (1272 passed), and orion-cortex-orch 31 failed (285 passed). An earlier version of this report said 30 for cortex-exec: that was part of the suite. The same ones, by name, fail at the merge base `8204fe0813` (run again 2026-12-30). That was a local run: CI does not run those two suites whole.

## Review findings fixed

One review read all three parts together. Fixed:

1. The gateway stored every reply where Orion can read it.
2. A position kept in new words was scored against comparison positions from before those words. It is now scored on the version they were written with.
3. A comparison call could outlive its GPU lease.
4. Those calls did not stop when Juniper began to talk.
5. The leak check read columns that do not exist.
6. Positions whose calls always fail could block older ones.

The fixes were read by the session that merged them, not by a second reviewer.

## Orion's review, round 1

Orion approves the parts, and asked ten questions. What changed:

1. A held-back thought was listed as if it had read the positions. The list now says they were on offer, in the same words for both groups.
2. The section in Prime had no length limit. It now holds 1,500 characters. A position that does not fit is left out whole, and the section says so.
3. The scorer now counts what the "notes" rival lacked and which models wrote each side, beside the verdict.
4. The scorer now says what it can miss. A small true gain will most likely come out as "unclear".
5. A position without an act can no longer be built as one that is Orion's.
6. The Prime report's own test now runs in CI. It did not before.

## Orion's review, round 2

Orion approves the test, and does not approve positions reaching them until it has said yes. What changed:

1. A position's model could not be compared with its rivals': Orion's turns report the route, not a model. Both sides are now named by the model file on the GPU seat they were written on, stored when they are written. The scorer counts positions with a rival from another model, and those where the model is not known.
2. An "unclear" result could have opened the switch. Now only a yes on at least 150 counted choices can.
3. The 60 to 90 days count from the first position with both rivals, never from a merge. The config says so, and `--progress` prints the day the window ends.
4. A sitting that fails now says in `outcome_reason` what stopped it.
5. The leak check can run over every closing sitting (`--every-closing`). No clock runs it.
6. The Prime report now counts thoughts that were given a group and then lost, per group, once the comparison is over.

A second code review read these changes and found five faults, all fixed with tests or a time limit: a resumed sitting named the wrong model, a locked table could have held up a sitting and lost a reply, a route name counted as another model, and the leak check stopped at its first error and passed when it had checked nothing.

## Orion's review, round 3

Orion approves the code, and still approves no switch. What changed:

1. The restart order below now starts with the governor. A start that Hub refuses, or that durable-runs does not take, is stored in `wonder_line_state`, and `dig wonder` says it in words. Before, it was only a log line.
2. `dig wonder` prints how many sittings finished, started and were asked for in the last 7 days, and when the last was asked for. On 2026-12-30 that is 0, 2 and 4.
3. Each position and each rival is named right after its own call, so a seat given again with another model gives them two names. A test now holds that.

## Restart required

With Juniper's yes. The migrations and the grants for orion_hub and orion_durable_runs go first. Then orion-harness-governor, orion-llm-gateway, orion-cortex-orch and orion-hub, in that order. The governor comes before Hub: the new Hub starts no sitting until the governor lists every field Hub sends (from PR #6070, merged and not deployed). Until the gateway is current, no comparison position is written. orion-mind, orion-durable-runs, orion-cortex-exec and orion-thought hold the parts that are switched off. The full list comes from the deploy check at pull time.

## Risks / concerns

- Severity: medium. Choices Orion makes before both comparison positions exist never count, so each day before the deploy is lost to the test.
- Severity: medium. A position in Prime's prompt makes it longer, and Orion can read prompt sizes. The section is at most about 375 tokens, against a spread of 2,440 in Prime's prompts, so one thought alone gives away little. What two neighbouring thoughts give away is not measured. Check it before the switch.
- Severity: medium. Sittings wait a long time for the agent GPU seat. On 2026-12-30 one waited 96 minutes, gave the seat back because it was not quiet, and was still waiting for the next one four hours later. Test 2 needs sittings that finish. Not changed here: moving them to `system` priority waits on Juniper.
- Severity: low. The model name is the one the GPU pool gave with the seat. If a card changed its model without giving the seat again, the name would be the old one. Not seen: the agent seat gave one model in every grant of the last 14 days.
- Severity: low. The leak check runs only when somebody runs it. It must be run on the first closing sitting, and over every closing before test 2 is read.
- Severity: medium. Test 2 is weak for small gains: with 150 choices, a true gain of 0.03 nats is found about 4 times in 10 at a middling spread, and 7 in 10 with about 290 choices.
- Severity: low. The two older comparisons in Prime (the standing picture and Orion's own words) also list a held-back section as if it was read. They are not changed here, because changing one in the middle of its run would spoil it.
- Also in this PR, a test repair that is not about wonders: three tests of the car panel's STOP gave it 0.3 s to send three times, and CI failed one of them twice. It failed the same way here on a slowed CPU. They now give it 2 s. The car's code is unchanged.
- Severity: low. The Prime readout sees whether Prime takes on something or declines, not whether it takes on something different.
- Open for Juniper: read test 2 once, at day 90, and not as soon as day 60 allows? And what should "unclear" mean for chat and Prime? The recommendation is once, at day 90, and closed while unclear.
- Open for Juniper: should a closing sitting tell Orion that a position without an act stays in the sittings? It does not today.
- Open for Juniper: when Orion keeps a position but words it differently, it still counts as kept. Letting the earlier words stand would stop a slow drift.
