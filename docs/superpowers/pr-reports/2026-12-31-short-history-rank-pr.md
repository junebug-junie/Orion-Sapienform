## Why this exists

When Orion takes something up on purpose, the next step can sit for hours because the GPU market says it is worth nothing. The market ranks a want against the same family's past acts. With only one to nine past acts, anything below the lowest of them scores exactly 0. On 2026-12-25 one chore from a daily letter bid nine times at rank 0, and was held eight of them, while its urgency rose from 0.34 to 0.45. It was being compared with a single past value.

## The broader arc

Orion choosing what to do and when. This came out of the design for aims (PR #6100), where a replay asked why pursuits wait so long. It helps pursuits with or without aims.

Orion approved this on condition that four questions were answered: how harm is measured later, the count for every family, the flat top rank, and where the queue replay is. They are answered on the pull request. Orion's review: https://github.com/junebug-junie/Orion-Sapienform/pull/6101#issuecomment-8247367398

After reading the answers Orion approved the merge, with no objection and no more questions: https://github.com/junebug-junie/Orion-Sapienform/pull/6101#issuecomment-8249790091

## What came before

- PR #5990 let a pursuit's next turn start by itself. Those are the turns this rule was holding.
- PR #5983 made the record of a pursuit.
- The market already has the same guard for wants that carry an event: under 10 past events it does not rank among them. This gives past acts the same guard.

## Related tickets

A promise Orion had just made was starting at value 0 and waiting behind all other work (issue #3640, closed). That was fixed for promises only. This is a similar symptom with a different cause. No open ticket covers it.

## What this changes

A pursuit or a letter chore with little history now competes by how long it has really waited, so it is no longer held at zero. By replay of the GPU queue, the median wait of a pursuit turn would fall from 210 to 82 minutes (7 turns, 28 days). The script and its output are below.

## What this does not do

- It does not put pursuits first. Their net would be about 0.72, and other work on those lanes often bids higher.
- It does not change any family with 10 or more acts to rank among in 30 days, promises, or wants ranked among past events. An act counts when the family had closed one before it. The replay counts this for every family: the next smallest is reminiscence with 26, and the smallest graded one has 30.
- It is not verified on the running system. The numbers come from replays of stored decisions.

## Summary

- Under 10 past acts, a want's rank is its own urgency (`value_basis` `short_history`).
- From 10 past acts on, nothing changes.
- A read-only replay shows which families this touches.

## Outcome moved

28 days of stored decisions. Five families change, 58 decisions in all:

| Family | Wants | Median rank | Wants that bid at net 0 or less, and for how long |
|---|---|---|---|
| Pursuits | 5 | 0.00 -> 0.68 | 5 wants: 0.9 to 4.1 hours |
| Letter chores | 4 | 0.00 -> 0.43 | 1 want: 4.3 hours |
| Wonder sittings | 11 | 0.80 -> 0.56 | 3 wants, one bid each |
| Orion's own PR fixes | 5 | 1.00 -> 1.00 | none |
| Co-play | 3 | 0.50 -> 1.00 | none |

With the new rule none of these bids is at net 0 or less. Only the first two families are held by their bids. Wonder and PR fixes carry their value into the GPU queue's order. Co-play's bid is recorded and nothing obeys it.

## Current architecture

`rank_value` in `orion/physiology/appetite.py` took the percentile among whatever past acts there were. It used the want's own urgency only when there were none.

## Architecture touched

The market's ranking rule, which runs in `orion-durable-runs`.

## Files changed

- `orion/physiology/appetite.py`: the rule, and `ACT_HISTORY_MIN = 10`.
- `orion/physiology/tests/test_appetite.py`, `orion/physiology/tests/test_prime_charge.py`: five new tests; one existing test got a longer history.
- `services/orion-dream/tests/test_physiology_bind.py`: its made-up dream history had 9 acts to rank among and now has 11. The live dream family has 81 acts in 30 days, so the rule does not touch it.
- `services/orion-durable-runs/evals/short_history_rank_replay.py`: the replay.
- `scripts/analysis/replay_aim_floor_queue.py`: the queue replay behind the waiting times.
- `orion/schemas/physiology_want.py`, `orion/inner_state_registry.py`, `services/orion-durable-runs/README.md`: the words that describe the rank.

## Schema / bus / API changes

- Added: a new value, `short_history`, in the free-text field `value_basis`. Nothing that reads the field matches on the old labels.
- Removed, renamed: none.
- Behavior changed: the rank of a family with 1 to 9 past acts.
- Compatibility notes: none needed.

## Env/config changes

None. There is no switch: rollback is a revert.

## Tests run

```text
orion/physiology/tests: 432 passed
services/orion-durable-runs/tests: 2084 passed, 733 skipped (many need a test database; CI has one)
With the old rule put back: the 5 new tests fail
```

## Evals run

```text
services/orion-durable-runs/evals/short_history_rank_replay.py --days 28
self-check: the old rule on the rebuilt history gives the stored rank on 56 of 58 decisions of the changed families
(both misses are co-play on 2026-12-13: the market's history was minutes old and lacked the newest act)

scripts/analysis/replay_aim_floor_queue.py (the GPU queue, 28 days, 7 pursuit turns; same file as in PR #6100)
all turns changed at once, every job holding its seat for its real length:
  check: today's rule in the model gives every job its real start. It is fed the real moments seats came free,
  so this proves the rule and the bookkeeping, not the forecast
  pursuit waits, min: 27 61 113 210 236 285 423 -> 27 31 61 82 152 184 192
  other jobs: 123 of 832 later (median 7 min, p90 19, worst 44), none sooner, +1.3 min on average over all
Seven older fixture evals, run by the reviewer on main and on this branch: identical output
```

## Docker/build/smoke checks

```text
Not built. No dependency or image change.
```

## Review findings fixed

- Finding: for a family that acts less than about twice a week the rule is permanent, not a cold start.
  - Fix: the module text says so. See Risks.
  - Evidence: co-play has 4 acts in 30 days.
- Finding: the replay counted repeated bids, which overstates the change.
  - Fix: it now also prints wants, and how long each kept bidding at net 0 or less.
  - Evidence: the table above.
- Finding: a comment said a graded family can never be here. It can, if its acts overlapped.
  - Fix: the comment, and a test.
- Finding: Prime's credit can now reach these wants.
  - Fix: a test. A want at rank 0 still gets none.

- Finding (CI, not the reviewer): a dream test failed, because its made-up history was under the new minimum.
  - Fix: a longer history in the test.
  - Evidence: the dream, consent and market replay tests pass.

## Restart required

After the merge and with Juniper's yes, `git pull` on the primary checkout. It rebuilds eight services, because its planner rebuilds everything that imports the changed file:

```text
orion-durable-runs          the only one that runs the changed rule
orion-hub
orion-mind
orion-thought
orion-sql-writer
orion-substrate-runtime
orion-attention-runtime
orion-equilibrium-service
```

Hub and Orion's thinking services restart too, so a chat or a run can be interrupted. `scripts/check_ready_to_pull.py --pr 6101` says READY: no migration, grant or setting is needed first.

## Risks / concerns

- Severity: medium. Concern: a rarely used family that has waited a long time ranks near 1. That was already so for a family with no history. Mitigation: prices, lanes and heat still apply.
- Severity: low. Concern: other work waits a little longer. With real seat lengths, 123 of 832 jobs start later, by 7 minutes at the median and 44 at worst. Mitigation: 14 days after the deploy a coding session runs `short_history_rank_replay.py --deployed <time>`. It says harm when these families hold over 10% of the seat time (about 3% in the 14 days to 2026-12-31) and other work's p90 wait grew by over 30 minutes. Both are needed, because the wait alone swings from day to day for other reasons. On harm, the rank of a rare family gets a ceiling.
- Severity: low now. Concern: co-play and Orion's PR fixes rank 1.00 each time, for as long as they stay rare. Nothing obeys those two bids today; a PR fix's value does order the GPU queue, and it was already 1.00 under the old rule. Mitigation: before either bid is made to bind, its ceiling is decided first.
- Severity: low. Concern: seven pursuit turns is a small sample. The cause is clear; the size of the gain may move.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6101
