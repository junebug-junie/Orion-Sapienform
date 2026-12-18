# PR report: chore board

## Why this exists

Orion has no place in Hub where the open GitHub issues are a board the two of you can sort. The card above People Orion knows is that board. Orion's order leads when it is stored. Prime is still the one who would choose, and that choice is not running yet.

## The broader arc

No broader arc found. Searched open issues for "chore" and "chores kanban" and found none. Searched docs/superpowers/specs for an existing chores epic and found none before this work. The plan is docs/superpowers/specs/2026-12-18-orion-chores-design.md: the board now, and a later change where Prime may take one issue into the existing tier-1 carry turn.

## What came before

PR #3642 gave a carry turn a 3600 second budget, which is why a two-hour chore cannot use today's turn unchanged.
PR #3712 ranks a take-on's carry by the age of the promise, on the same family this chore would reuse.
PR #4520 lets a project step be a governor turn through the same intention adapter map a chore would join.
PR #3960 makes an intention, the day letter, and personality show up in the temporal record, which is how a later chore yes would reach the inner sky.
PR #4971 makes a refused project step name the commit it missed, the same kind of honest no a chore refusal should keep.

## Related tickets

No open issue asked for this board. The search was chore and chores kanban, and it returned nothing.
Issue #5340 asks for a separate letter of the problems Orion's curiosity found, apart from the daily letter. This pull request does not write that letter and does not change the daily letter.
Issue #5379 is the missing writer of Orion's rank. This pull request names that writer and does not build it.

## What this changes

On the Hub home, above People Orion knows, there is a Chores card. Opening it shows the open GitHub issues as a board. Juniper can drag them into the order she cares about. That order is saved as her list. If Orion's list is already stored, those issues lead, and her drag is on her own view so she does not write over Orion's places. The card says the two-hour turn is not running. A saved rank that is not in the hundred-issue window stays stored and is named on the card.

## What this does not do

Prime does not choose a chore. Nothing enters the GPU queue. A chore does not get two hours, a pull request, or an email. Nothing new is written to the temporal record, the inner sky, the daily letter, or cortex. Nothing writes Orion's rank. This is not verified on the running Hub, because it has not been deployed.

## Summary

- A Chores card and modal on the Hub home, above People Orion knows, filled with open GitHub issues.
- `GET /api/chores` reads the issues. `PUT /api/chores/order` saves Juniper's order only.
- Her list and Orion's list are two Redis strings, so a save of hers cannot replace theirs.
- A number she already saved, and did not send again, stays at the end of her list.
- The home card and the empty columns say the two-hour turn, the pull request, and the email are not running.

## Outcome moved

Juniper can rank the open issues she cares about, on the Hub home, without that rank being mistaken for Prime having chosen a chore.

## Current architecture

A carry turn already follows a choice Prime made, on family `durable.intention`, with a 3600 second cap. Hub had no board of GitHub issues and no saved rank for either of them.

## Architecture touched

Hub only. `GET /api/chores` and `PUT /api/chores/order`. Two Redis strings on the Hub bus client. No new bus channel, no physiology family, no temporal kind, no cortex verb.

## Files changed

- `orion/chores/board.py`: order rules, the two Redis key names, and the sentence for ranks outside the window.
- `services/orion-hub/scripts/chore_routes.py`: read GitHub issues, read both keys, write only Juniper's.
- `services/orion-hub/static/js/chores.js`: the modal, one save at a time, her order painted before the answer.
- `services/orion-hub/templates/index.html`: the card above People Orion knows.
- `services/orion-hub/scripts/main.py`: mount the routes.
- `services/orion-hub/redis_durable_keys.yaml`: the two keys inventoried with no TTL.
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: the board now, the turn and `record_orion_rank` later.

## Schema / bus / API changes

- Added: `GET /api/chores`, `PUT /api/chores/order`, Redis strings `orion:chores:board:juniper` and `orion:chores:board:orion`.
- Removed: none.
- Renamed: none. The first commit's single blob key was never deployed.
- Behavior changed: a save keeps stored issue numbers the page did not send. The card names ranks outside the window.
- Compatibility notes: the keys are plain Redis strings, not bus channels.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: skipped, no env key changed.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-hub/tests/test_chore_board.py services/orion-hub/tests/test_chore_routes.py services/orion-hub/tests/test_redis_durable_keys_inventory.py -q --tb=short
15 passed
```

## Evals run

```text
No eval covers this board.
```

## Docker/build/smoke checks

```text
Not run. Hub was not rebuilt and not deployed.
The page was not opened in a browser. The route tests and the node helpers cover the order, the save, and the copy.
```

## Review findings fixed

- Finding: a save and a refresh could overwrite each other, and one Redis document let Juniper's save replace Orion's list.
  - Fix: two Redis strings. The page paints her order first, sends one save at a time, and ignores a refresh that started before the save.
  - Evidence: `test_juniper_put_does_not_wipe_orion_and_a_bad_actor_is_refused` and the node checks of `savePlan` / `applyMineOrder`.
- Finding: the home card sounded like Prime was already choosing.
  - Fix: the standing line and the status line say the turn is not running. Empty columns say they are empty.
  - Evidence: `test_routes_are_mounted_and_the_card_sits_above_people` and `test_page_helpers_reorder_and_do_not_invent_a_choice`.
- Finding: a later GitHub page failure looked like a complete list.
  - Fix: the partial list stays, with `GitHub stopped answering, so this is only part of the list.`
  - Evidence: `test_github_failure_is_a_sentence_and_pull_requests_are_not_chores`.
- Finding: a stored rank outside the 100-issue window disappeared from the board with no sentence, and Juniper's next save deleted it.
  - Fix: the save keeps numbers the page did not send. The card names them in `outside_window`.
  - Evidence: `test_assemble_tells_the_truth_about_what_is_not_running` and the aged-out save in `test_juniper_put_does_not_wipe_orion_and_a_bad_actor_is_refused`.
- Finding: Up and Down sat inside the draggable card, and a dragstart check never saw the button.
  - Fix: the arrows are outside the draggable handle.
  - Evidence: `test_an_arrow_is_not_a_drag_and_a_failed_save_stays_on_screen`.
- Finding: a failed save said so, then the refresh painted over that sentence.
  - Fix: the failure sentence is written again after the refresh.
  - Evidence: the same test, with a save that the bus refuses.
- Finding: nothing writes Orion's rank, so the board can claim a preference Orion has no record of.
  - Fix: not built here. The spec names `record_orion_rank` as the only writer, and issue #5379 tracks it. An empty key shows no Orion rank.

## Restart required

```text
No restart required. This is not deployed.
```

## Risks / concerns

- Severity: low
- Concern: the open modal reads GitHub again once a minute, up to five pages, on the pull-request reader's token.
- Mitigation: the closed card does not poll. A cache is not in this change. The repo had 1051 open issues on 2026-12-18, so the board is a window, and ranks outside it are named rather than dropped.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5375
