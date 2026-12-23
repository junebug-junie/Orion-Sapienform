## Why this exists

An explorer may ask a small model which of several equally good next steps to take. Until now it could ask only while Prime was `gathering`, and that state was on for 84 seconds in all between 2026-12-16 and 2026-12-22. So the picks would almost never run. Juniper chose on 2026-12-22 to allow them while Prime is at rest too, and never while Prime thinks (issue #5707). The rule is `pick_refusal` in `orion/exploration/rules.py`.

## The broader arc

Step 7b of Orion's persistent presence and mesh cognition epic (issue #5159). The design is `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`. It wants Orion to look into things between Prime's thoughts without slowing Juniper's chat.

## What came before

- PR #5703 built the model pick and allowed it only while Prime is `gathering`. This changes that one rule.
- PR #5667 scheduled the cleanup of the shared model-call counter. This does not touch it.

## Related tickets

- Juniper was asked whether picks may run while Prime is at rest, and said yes: Fixes #5707.
- The model-call counter still needs a live proof with a real caller: part of issue #5619.
- Only about one tie in four has enough words to show to a model, which this does not change: issue #5717.
- The parent epic: issue #5159.

## What this changes

- Nothing visible yet. `MODEL_CALL_EXPLORATION_SHARE` stays 0, so no model is asked.
- Once Juniper raises the share, a pick may run while Prime is at rest or `gathering`. A replay of 6 days gives at most about 15.6 picks a day, against 0.2 under the old rule.
- A pick is refused, by name, when Prime is OFF or its saved state is old, when a thought is open, and when the saved body is anything but `engaged` or `idle`.
- `/health` on orion-explorer has a new count, `model_picks.not_asked`: ties nobody was asked about because of Prime's state, by reason.

## What this does not do

- It does not turn the picks on, and it does not show that a model picks better than code (issue #5709).
- It is not a perfect stop. The saved state can be up to 45 s behind Prime. The body in it comes from a reading that is renewed about every 2 minutes, and that reads `unknown` after 6 minutes without a new one. A strain, a thought or the OFF switch that has just begun may miss one pick. A thought that begins in the 30 s wait for a seat does not stop a pick either. And a pick that already runs is not cut off: on the one card where the two can meet (chat's), a thought, or Juniper's own turn, would wait behind it for up to 60 s. Both windows are in issue #5789.
- The live path is UNVERIFIED. Nothing here is deployed.

## Summary

- One pure rule, `pick_refusal(state, now)`. OFF is checked first, because a missing or old state also reads as `low_activity`.
- orion-explorer uses it before it asks. orion-durable-runs uses it again after the bid and before the call, and gives the place at the counter back on a no.
- A Redis read that fails is a no: `prime: unread`.
- The body-economy contract lists the rule as a reader of the body, so its check now sees it.

## Files changed

- `orion/exploration/rules.py`: the rule and the two allowed sets.
- `services/orion-explorer/app/{main,coordinator}.py`, `services/orion-durable-runs/app/{prime_presence,exploration_pick,main}.py`: the two readers.
- `config/physiology/contract.yaml`, `orion/regulation/arousal_view.py`: the contract row and a note.
- The design document, two READMEs and the tests.

## Schema / bus / API changes

None on the bus. `/health` of orion-explorer gains `model_picks.not_asked`.

## Env/config changes

None.

## Tests run

```text
orion/exploration/tests/test_rules.py            22 passed
services/orion-explorer/tests (real Postgres)    129 passed
durable-runs pick + presence (real Postgres)     33 passed
scripts/check_body_economy_contract.py           OK (135 modules, all registered)
```

After `main` was merged in on 2026-12-23 (twice, no conflicts): `test_rules.py` 22 passed, `test_exploration_pick.py` 27 passed and 1 skipped (it needs a database), and the contract check is OK. The explorer tests on real Postgres ran in CI after the first merge, on commit 774e7fed5: the job `explorer — rules, ledger, readers and the role on a real Postgres` passed.

After Orion's second round: `test_exploration_pick.py` 28 passed and 1 skipped (it needs a database), with the new test for Juniper's message cap.

## Evals run

None. The share is 0, so no model is asked.

## Docker/build/smoke checks

No image was built. Both Dockerfiles copy the whole `orion` directory.

## Review findings fixed

- Finding: the contract file said the pick reads no body state, and its check could not see the new refusal.
  - Fix: `PICK_BODIES` is typed with the body's own schema, so the check sees the module. A row for `orion/exploration/rules.py` was added and the old row corrected.
- Finding: the saved state can lag what is true now.
  - Fix: stated in the README and above. Accepted while the share is 0.

Found in Orion's first round (2026-12-23):

- Finding: the README said the body reading can be 6 minutes old, which reads as the usual case.
  - Fix: it now says what was measured live: the reading is renewed about every 2 minutes, and 6 minutes is when a reading with no successor turns into `unknown`. A fresh read in orion-durable-runs would read the same reading, one Prime save fresher at most (15 s usually, 45 s at the limit), so none was added.
- Finding: a thought that begins while the pick waits for a seat does not stop it, and nobody has measured whether the two meet on one card.
  - Fix: none here. Issue #5789, to be settled before the share goes above 0.
- Finding: the answer to Orion's first review, and the README, said the body's bid prices heat. It does not.
  - Fix: the README now says what the code does. Heat is never charged to a want (`orion/physiology/choice.py` lists it as unpriced), and this family has no measured energy, so the bid charges the lane only. A hot or unread cabinet is stopped by the GPU pool, which grants no new background call then (`orion/gpu_pool/shed.py`). The other cause of strain, a GPU queue that lasts, is not read at the time of the call: the live queue is rule R33, not built (issue #5619).

Found in Orion's second round (2026-12-23):

- Finding: the report named one window in which a thought does not stop a pick (the 30 s seat wait). There is a second: a pick that already runs on chat's card keeps its slot, and that card has one slot, so a thought or Juniper's turn waits behind it. The pool takes a borrowed slot back from a waiting owner, but lets the running call finish, for 60 s at most, and the pick's own limit is 60 s.
  - Fix: none in code. Both windows are now named above, in the README and in issue #5789, to be settled before the share goes above 0. Checking Prime again when the seat is granted would close the first window only; keeping the pick off chat's card closes both.
  - How likely, measured on 2026-12-23: a pick reaches chat's card only when the fast card (10 slots), the two agent cards and hecate's are all busy, and only while Juniper has chat's card lent (it is lent now). The pool's event table holds 30 days (2026-11-23 11:16 UTC to 2026-12-23 11:13 UTC). In them 48,538 small calls of this class were granted, and 3 ran on chat's card, all in one minute on 2026-12-07 08:53 UTC. No call that owns chat's card was admitted in the minutes around them, so the collision itself has not been seen. In the last 7 days (to 2026-12-23 11:12 UTC) all 5,977 ran on the fast card.
  - Which 60 s: a pick that is alive runs to its own 60 s limit, and a waiting owner's recall also ends it 60 s after the owner starts to wait. A pick whose caller hangs loses the slot sooner, 30 s after its last heartbeat, and the slot is free at that moment (seen live on 2026-12-07).
  - For scale: calls that own chat's card already waited over 60 s 126 times in the same 30 days, for other reasons that nobody has traced (issue #5817). No pick has ever run.
- Finding: it was not checked whether Juniper's daily message cap can refuse this bid.
  - Fix: it cannot, and a test now pins that (`test_the_real_market_funds_a_pick_when_junipers_message_cap_is_spent` in `services/orion-durable-runs/tests/test_exploration_pick.py`: the picker's own want, the real market, the cap spent, and the pick still runs). The cap is a line a bid can hit only when the want counts a message to her. The pick's want states one cost, 60 s on a lane; its family has no fixed message cost and no act history to measure one from. The README says so.

## Restart required

After the merge, a pull on the primary checkout is the deploy. It needs Juniper's yes. The planner lists 7 services for this change: `orion-dream`, `orion-durable-runs`, `orion-explorer`, `orion-hub`, `orion-substrate-runtime`, `orion-thought` and `orion-mind`. Restarting Hub cuts off any chat reply in progress. There is no migration and no grant.

Check after it: `/health` on `orion-explorer` shows `model_picks.not_asked`, and `/health` on `orion-durable-runs` still shows `exploration_pick` with a share of 0.

## Risks / concerns

- Low. With the share at 0 no model is asked. A new orion-explorer beside an old orion-durable-runs only gets a no at rest.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5772
