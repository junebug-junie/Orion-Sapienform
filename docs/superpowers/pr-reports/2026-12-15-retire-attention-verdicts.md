## Why this exists

When Juniper clicked Resolve or Dismiss on one of Orion's attention loops, Orion could not attend to that thing again for 48 hours. Juniper asked for that to stop: "I don't want my view to matter. I just want orion's attention to be real."

## The broader arc

The design is "what wins Orion's attention should change what Orion does next" (PR #5104, `docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md`). This is the first half of its patch 2. The second half removes the Cognitive Loops panel from Hub. Patch 3 offers the winner to Prime and tests whether that changes what Orion does.

## What came before

- PR #1078 added the rule that a resolved or dismissed loop cannot win. This removes that rule.
- PR #1879 made the rule lapse after 48 hours. This removes the timer with it.
- PR #5121 was patch 1. It keeps the contest running when a call hangs.

## Related tickets

No ticket asks for this change; it comes from the design. The attention contest stopped for 41 hours in December and stays under watch (issue #5004). This does not touch that.

## What this changes

A Resolve or Dismiss no longer changes what Orion attends to. The contest also makes one less database query per round.

Nothing looks different on the day it ships. Juniper's last click on an attention loop was on 2026-10-24, so no loop is barred now. The panel also has no Dismiss button for any of the 19 loops that won in the last 7 days: 8 never appear in it and 11 are shown without buttons.

## What this does not do

- It does not remove the panel or its buttons. Until that ships, a click still hides a card from the panel and still saves a row, but the contest ignores it.
- It does not delete the table or any row. Memory confirmation, Orion's own acts and the temporal self use it as before.
- It is not deployed. It is UNVERIFIED on the running system.

## Summary

- Deleted `orion/substrate/attention/verdicts.py` and the `verdict_lookup` argument of `build_open_loops`.
- Removed the setting `ORION_ATTENTION_VERDICT_EXCLUSION_TTL_HOURS`.
- A test puts a fresh dismissal in the database and checks that the loop still wins and that the verdict table is not read.
- Comments that pointed at the old rule now say what is true. The reasoning behind it is kept in `docs/notes/2026-12-15-retired-attention-verdict-rule.md`.

## Outcome moved

Behavior: a human verdict has no path into the contest. This is acceptance check 7 of the design.

## Current architecture

Each contest round asked `attention_loop_outcome` which competing loops had a resolve or dismiss in the last 48 hours, and dropped those before ranking.

## Architecture touched

`orion-substrate-runtime`, through the shared code in `orion/substrate/attention`.

## Files changed

- `orion/substrate/attention/verdicts.py`: deleted
- `orion/substrate/attention_broadcast.py`, `orion/substrate/attention/scoring.py`: no lookup
- `services/orion-substrate-runtime/.env_example`, `docker-compose.yml`, `README.md`: setting removed
- `orion/substrate/attention/implicit_outcome.py`, `orion/substrate/attention/salience.py`, `orion/grammar/act_ledger.py`, `orion/schemas/attention_salience.py`, `orion/autonomy/world_settlement.py`, `scripts/attention_loop_decay_digest.py`, `services/orion-hub/scripts/attention_loops_store.py`: comments only
- `scripts/analysis/replay_attention_eligibility.py`: dropped the removed argument
- tests: one deleted with its module, two added, the rest no longer stub the lookup

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `attention_loop_outcome` is no longer read by the contest
- Compatibility notes: no other caller used `verdict_lookup`

## Env/config changes

- Added keys: none
- Removed keys: `ORION_ATTENTION_VERDICT_EXCLUSION_TTL_HOURS` (orion-substrate-runtime)
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: `--check` exits 0. The script adds keys and does not remove them, so the old line is still in the live `.env`. Nothing in this branch reads it.
- skipped keys requiring operator action: none

## Tests run

```text
New contest test, whole file, on the old code: 1 failed, 21 passed. On this branch: 22 passed.
New order-and-cut test with the cut removed: 1 failed. On this branch: passed.
orion/substrate/tests plus seven attention and act test files: 1590 passed, 52 skipped, 2 failed (both fail on main).
orion-substrate-runtime tests and evals (without test_grammar_consumer_integration.py):
  701 passed, 6 skipped, 14 failed, 9 errors. Same 14 and 9 as before.
tests/test_attention_world_first_parity.py: 2 failed, both also on main (its stored expected output is out of date).
```

## Evals run

```text
The five-node contest scenario in tests/fixtures/world_first_parity gives byte-identical output on main and on this branch.
Live, read only, loop ids starting open-loop- (the only ids the contest has): 0 resolve or dismiss rows in the last
  48 hours; the newest is 2026-10-24 18:24Z. Without that filter there are 6, all answers to memory questions
  (memory-confirm-), which the contest never saw.
Live, the removed query in pg_stat_statements, read as postgres, summed over its four entries.
  START VALUE: 3,875 calls at 2026-12-15 19:36:14Z (3,855 at 18:08Z). This is the main check. Read it again just after the
  restart and 24 h later: those two must be equal while contest rows keep arriving.
  Supporting check Orion's own role can run: seq_scan on attention_loop_outcome, 30,017 at 19:36:19Z. The removed query adds
  about 9 an hour, but other readers added 109 between 19:27Z and 19:36Z, so this number alone proves nothing.
Live, the last restart of this service (2026-12-15 16:58Z): 227 s between contest rounds. Over 7 days the median is
  147 s and 95% are under 255 s, so that restart cost no measurable attention.
```

## Docker/build/smoke checks

```text
docker compose config for orion-substrate-runtime: exit 0. No image built.
```

## Review findings fixed

- Finding: the new test passed on the old code when its whole file ran, because the old lookup kept a connection an earlier test had opened.
  - Fix: the test now replaces `connect` on the engine class.
  - Evidence: the whole file fails on the old code and passes here.
- Finding: no remaining test covered the limit on how many loops compete.
  - Fix: `test_max_open_keeps_the_first_signals_in_order`.
  - Evidence: it fails with the limit removed.
- Finding: an unused logger and two comments that were no longer true.
  - Fix: removed and corrected.
  - Evidence: `orion/substrate/attention/scoring.py`, `orion/substrate/attention/salience.py`, `orion/autonomy/world_settlement.py`

## Restart required

Only after merge, and only after Juniper says yes to this restart. From the clean primary `main` checkout:

```bash
scripts/safe_docker_build.sh orion-substrate-runtime up -d --build
```

## Risks / concerns

- Severity: low
- Concern: PR #1078 was added because a few closed loops kept winning without end. If one source gets stuck on top again, a Dismiss will not stop it.
- Mitigation: the scoring that got stuck in July is gone. Most sources now compete only when they are unusual for themselves, and about half of all rounds have no winner. `world:hub` is an exception: every browse counts as unusual (issue #5180). Most sources have an on/off setting, which needs a restart but no code change.
- Issues opened: four attention tests already fail on main (issue #5169); `world:hub` always counts as unusual (issue #5180); an "acted" verdict closes a concern in the temporal self (issue #5181). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5168
