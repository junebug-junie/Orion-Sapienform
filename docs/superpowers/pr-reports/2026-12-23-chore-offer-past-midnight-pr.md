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
- It is not verified on the running system. It needs a merge and a restart of `orion-hub` and `orion-mind` first.
- A chore that is already held when this is deployed was stored without its id, so it can still use up one more day. That retry stores the id, so the midnight after costs nothing. Live on 2026-12-23 this is chore `48539aabd1725fdb` (issue #5423), if Orion still holds it at the next midnight in Denver. Its second `offered` row is expected and is not a failure of this fix.

## Summary

- Prime no longer repeats an offer that Hub stored on an earlier day (`lived_retry_issue` in `orion/chores/turn.py`).
- Hub now keeps the concern id of the offer next to its day, and Prime compares that id with the chore it holds. Orion suggested this in review; the first version worked the day out from the id's hash.
- A board Hub could not read no longer triggers a repeat, and Prime logs `prime_chore_order_unread`.
- `orion-prime-tests` now also runs when `orion/chores/**` changes.

## Outcome moved

One held chore now uses one day of offers, not two.

## Current architecture

`lived_retry_issue` returned any open chore whenever Hub's `offered_day` was not today, which is true again for the same chore after midnight.

## Architecture touched

Prime's chore offer step in `orion-mind`, Hub's `POST /api/chores/lived` and `GET /api/chores`, and the Redis string `orion:chores:board:progress`.

## Files changed

- `orion/chores/turn.py`: the fix
- `services/orion-mind/tests/test_prime_loop.py`: five tests that run the real offer step and contest hourly across midnight, and one that a held or waiting chore stops a second one
- `services/orion-hub/scripts/chore_routes.py`: keep the id with the day
- `services/orion-mind/app/prime_loop.py`: log a board Hub could not read
- `services/orion-hub/tests/test_chore_turn.py`: the id through Hub's real routes, one row when the day did not save, a late retry, and a state with two chores
- `.github/workflows/orion-prime-tests.yml`: run on `orion/chores/**`
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: which day an offer counts for

## Schema / bus / API changes

- Added: `offered_concern_id` in `orion:chores:board:progress` and in the `GET /api/chores` answer. No bus or registry change.
- Compatibility notes: an old Hub drops the key and an old Prime ignores it, so either can be rolled back. With a new Prime and an old Hub, the bug stays as it was.

## Env/config changes

None. `python3 scripts/check_env_template_parity.py` passes.

## Tests run

```text
services/orion-mind: pytest tests                          665 passed
services/orion-hub: pytest test_chore_{turn,routes,board,now_read}.py   52 collected: 47 passed, 5 skipped (page tests; no node in this run, CI fails instead of skipping)
Before the fix: the two midnight tests fail (second stored row on 2026-12-22).
With the id comparison removed: both midnight tests and the unread-board test fail.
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

- Finding (second review): a late retry for a chore that had left could wipe the stored id of the chore Prime holds now.
  - Fix: a retry with no id does not replace an offer with an id on the same day. Its row is still written.
  - Evidence: `test_a_late_retry_for_a_chore_that_left_keeps_the_newer_offers_id`

- Finding (Orion's third review): the change-over for a chore held at the deploy had no test, and its second row could be read as a failure.
  - Fix: a test runs it across two midnights, and the expected row is named here and on issue #5450.
  - Evidence: `test_a_chore_offered_before_the_id_was_kept_repeats_once_and_then_not_again`
- Finding (Orion's third review): nothing tested that Prime holds at most one chore, or what two would do.
  - Fix: the stored id is now looked for among every chore in the state, not only the first, and both have a test.
  - Evidence: `test_prime_is_not_offered_a_second_chore_while_one_is_held_or_waiting`, `test_with_two_chores_in_state_the_stored_one_is_found_in_either_place`

## Restart required

`orion-hub` first, then `orion-mind`, after the merge and with Juniper's yes.

## Risks / concerns

- Severity: low
- Concern: PR #5769 also edits `test_prime_loop.py` and `orion-prime-tests.yml`.
- Mitigation: whichever merges second merges main first.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
