## Why this exists

When Orion was offered a chore late in the day, the same offer was counted again after midnight in Denver, so the next day had no new offer even after the chore was gone. This happened live on 2026-12-22: the chore was recorded as offered on both days, a new promise pushed it out at 19:12 UTC, and that day's offer was already spent.

## The broader arc

The Orion chores arc (`docs/superpowers/specs/2026-12-18-orion-chores-design.md`): Prime, the slow loop that holds what is on Orion's mind between conversations, is offered one open GitHub issue a day and may say yes or no.

## What came before

- PR #5425 built the daily offer, including the retry for an offer Hub did not store. This narrows that retry.
- PR #5603 fixed the crash that stopped every offer. Orion's review question on it is how this bug was found.

## Related tickets

- A chore that waits past midnight in Denver uses up two days of offers. Fixes #5624
- The first chore carried from a yes to a pull request has not been seen live yet: issue #5450.

## What this changes

A chore that Orion still holds, or that still waits for a slot, after midnight counts only for the day it was offered. When it leaves, that day's offer is still there.

## What this does not do

- A yes or a no still counts for the day it is given, so a chore from yesterday that is answered today means no new offer today.
- If Hub could not store the offer until after midnight, it is stored under the new day and uses it up. Hub only stores today.
- It does not repair the offer already lost on 2026-12-22.
- It is not verified on the running system. It needs a merge and an `orion-mind` restart first.

## Summary

- Prime no longer repeats an offer that Hub stored on an earlier day (`offer_is_stored` in `orion/chores/turn.py`).
- The offer's day is read from the concern id, a hash of the issue and the day. `opened_at` cannot be used: a seat from the waiting list restarts it (`orion/prime/slots.py`, `_seat`).
- A board Hub could not read no longer triggers a repeat.
- `orion-prime-tests` now also runs when `orion/chores/**` changes.

## Outcome moved

One held chore now uses one day of offers, not two.

## Current architecture

`lived_retry_issue` returned any open chore whenever Hub's `offered_day` was not today, which is true again for the same chore after midnight.

## Architecture touched

Prime's chore offer step in `orion-mind`, through `orion/chores/turn.py`. Hub's route is unchanged.

## Files changed

- `orion/chores/turn.py`: the fix
- `services/orion-mind/tests/test_prime_loop.py`: four tests that run the real offer step and contest hourly across midnight
- `services/orion-hub/tests/test_chore_turn.py`: the id check
- `.github/workflows/orion-prime-tests.yml`: run on `orion/chores/**`
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: which day an offer counts for

## Schema / bus / API changes

None.

## Env/config changes

None. `python3 scripts/check_env_template_parity.py` passes.

## Tests run

```text
services/orion-mind: pytest tests                          663 passed
services/orion-hub: pytest test_chore_{turn,routes,board,now_read}.py   49 passed
Before the fix: the two midnight tests fail (second stored row on 2026-12-22).
With the retry removed: the never-stored test fails.
With the order_error guard removed: the unread-board test fails.
```

## Evals run

`orion-mind` has no evals folder. The change is a yes/no rule, covered by the tests above.

## Docker/build/smoke checks

Not run. No dependency, image or compose change.

## Review findings fixed

- Finding: one failed Redis read in Hub after midnight still caused a repeat.
  - Fix: `lived_retry_issue` does nothing when the board carries `order_error`.
  - Evidence: `test_one_unread_board_after_midnight_does_not_repeat_a_stored_chore_offer`
- Finding: the design doc promised more than the code does.
  - Fix: it now names the two cases that do use up the new day.
  - Evidence: `docs/superpowers/specs/2026-12-18-orion-chores-design.md`

## Restart required

`orion-mind` only, after the merge and with Juniper's yes.

## Risks / concerns

- Severity: low
- Concern: PR #5769 also edits `test_prime_loop.py` and `orion-prime-tests.yml`.
- Mitigation: whichever merges second merges main first.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
