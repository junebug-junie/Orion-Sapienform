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
- **Shared core:** `orion/curiosity/wonder_mine.py` works out which positions are *mine* from the rows each time. `tests/test_wonder_positions_gate.py` refuses the switch until `config/wonder_test.json` says when the test was read and what it said.
- **Self and chat:** `wonder_shown.py`, `self_now_gather.py`, `felt_state_reader.py`, `chat_stance.py`, `GroundingCapsuleV1.positions`.
- **Prime:** `POST /positions/prime-read` in orion-durable-runs, table `prime_position_arm`, readout `scripts/analysis/prime_position_holdback.py` with its size and stop rule fixed before any data.
- **Leak checks:** orion-cortex-orch no longer logs the start of a `wonder_move` request. `scripts/check_wonder_traces.py` had three queries on columns that do not exist; all are fixed, and it now looks in the vector store by exact id.

## Schema / bus / API changes

- Tables: `wonder_rival`, `prime_position_arm`. Both are hidden from Orion's read login.
- Added: `GroundingCapsuleV1.positions` (left out of the message while empty), `POST /positions/prime-read`, `not_embedded_routes` on the gateway's `/health`.
- Behavior changed: the gateway stores no embedding for replies on route `wonder`.

## Env/config changes

- Added: `HUB_LLM_GATEWAY_HEALTH_URL=http://127.0.0.1:8210` (orion-hub). The default in code is the same, so nothing breaks without it.
- `.env_example` updated: yes. The live `.env` was not changed.

## Tests run

```text
shared code (curiosity, wonder, evals, prime, harness, schemas, dig, scorer)      4792 passed, 41 skipped
orion-hub  -k "wonder or step_back or curiosity", with a throwaway Postgres        955 passed, 28 skipped
orion-mind, all                                                                  1028 passed
orion-llm-gateway, all                                                            838 passed
orion-durable-runs  -k "positions or prime or act or picture"                     307 passed, 126 skipped (most need a database)
```

- Before the last fixes, all of orion-durable-runs passed: 2047 passed, 675 skipped.
- 30 orion-cortex-exec tests and 31 orion-cortex-orch tests fail. The same ones fail on the commit this work started from.

## Review findings fixed

One review read all three parts together. Fixed:

1. The gateway stored every reply where Orion can read it.
2. A position kept in new words was scored against comparison positions from before those words. It is now scored on the version they were written with.
3. A comparison call could outlive its GPU lease.
4. Those calls did not stop when Juniper began to talk.
5. The leak check read columns that do not exist.
6. Positions whose calls always fail could block older ones.

The fixes were read by the session that merged them, not by a second reviewer.

## Restart required

With Juniper's yes. The migrations and the grants for orion_hub and orion_durable_runs go first. Then orion-llm-gateway, orion-cortex-orch and orion-hub, in that order; in any other order no comparison position is written until the gateway is current. orion-mind, orion-durable-runs, orion-cortex-exec, orion-thought and orion-harness-governor hold the parts that are switched off. The full list comes from the deploy check at pull time.

## Risks / concerns

- Severity: medium. Choices Orion makes before both comparison positions exist never count, so each day before the deploy is lost to the test.
- Severity: medium. A position in Prime's prompt makes it longer, and Orion can read prompt sizes. How much that gives away is not measured. Check it before the switch.
- Severity: low. The Prime readout sees whether Prime takes on something or declines, not whether it takes on something different.
- Open for Juniper: when Orion keeps a position but words it differently, it still counts as kept. Letting the earlier words stand would stop a slow drift.
