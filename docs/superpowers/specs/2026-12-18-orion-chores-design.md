# Orion chores

Status: the Hub board is in this change. The turn is not built.

Juniper's ask: a board of GitHub issues in Hub, above People Orion knows. She and Orion can each sort it. Orion's sort leads. Prime decides whether to take one. One a day is strongly encouraged and not required. A yes goes to the tier-1 GPU queue. A chore gets up to two hours, then a pull request. A hard block sends her an email. The choice shows in the temporal record, the inner sky, and the daily letter, and the act is tracked through cortex.

## Arsonist summary

A chore is an open GitHub issue Prime may take on. The board is how the two of them say what they care about. The work, once Prime says yes, is the same follow-through turn Prime already uses for a promise (`intention.carry`, family `durable.intention`, tier 1, system priority, agent lanes). It is not a new mind and not a second queue.

## Current architecture

Prime already takes a concern on and Hub orders one `intention.carry` run. That family is tier 1 by Juniper's decision on 2026-11-13: once the choice is made, doing it is upkeep, and the reserved share keeps other runs from crowding it out. The pool queue orders by priority, then age. This family's priority is `system`.

The carry turn's own cap is 3600 seconds (`INTENTION_TURN_TIMEOUT_SEC`). Prime will not take a concern on when fewer than two hours remain before the concern's horizon (`MIN_RUN_ROOM_SEC`). A GPU hold renews in short leases. The one-hour cap is the turn, not the lease.

People Orion knows is the card `#peopleCard` on the Hub home. The inner sky draws one dot per `temporal_self_event`. The daily letter already reads the organ roundup. A chosen act is a cortex verb or an act on the ledger. Prime's take-on is already a `make` act.

## Missing questions

None that change the shape. The two-hour budget cannot be one of today's one-hour turns, so the next change raises the carry ceiling to 7200 seconds for a chore only. Other carries stay at 3600. The concern itself lives 24 hours from the offer, so the two-hour room check still leaves a same-day yes possible. The run's own deadline is the moment of the yes plus two hours.

## Proposed schema / API changes

Built now:

- Two Redis strings, `orion:chores:board:juniper` and `orion:chores:board:orion`. Each is a list of issue numbers. First is cared about most. A save of one does not replace the other.
- `GET /api/chores`: the 100 most recently updated open issues, both orders, and the order Prime would see. If a later GitHub page fails after some issues are already in hand, the board keeps that part and says the list is incomplete.
- `PUT /api/chores/order`: `{actor: "juniper", issue_numbers: [...]}`. This route refuses any other actor. It writes only Juniper's string and answers `{saved, juniper_order, orion_order}`. It does not read GitHub again. A number already stored and not in this save stays at the end of her list, so a rank that has aged out of the window is not deleted. Nothing in this PR writes Orion's string.
- While the modal is open, the page loads the board again once a minute. It does not load while the modal is closed. There is no cache.

Order Prime sees: Orion's whole list leads. It is not interleaved with Juniper's. Every issue Orion ranked that is on the board, in Orion's order, comes before every issue only Juniper ranked, then anything neither ranked, newest update first. `orion_overrode` is that whole leading run: every in-window issue Orion ranked, not a pairwise swap with her first choice. A saved number that is not in the window stays in Redis and is named on the card (`outside_window`). It is not a card.

Not built yet, and named so the next change does not invent a second path:

- The only writer of `orion:chores:board:orion` will be `record_orion_rank` in `orion/prime/intention_sources/chore.py`, called from Prime's chore offer, never from the Hub page. Nothing writes that key today, so an empty list is the truth and the board shows no Orion rank. One call writes the Redis string, emits one `temporal_self_event` of kind `chore` carrying the ranked issue numbers, and keeps the act id from the ledger write beside that rank. The take-on stays Prime's existing `make` act. The rank is not a second model verb. Tracked as issue #5379.
- A Prime concern `chore:<issue number>`, opened at most once a Denver day, only when nothing is already chosen or working. The text is the encouragement. Prime may take it on or say no. A no is stored and is not offered again that day. The next issue is not silently started.
- Adapter `orion/prime/intention_sources/chore.py` on the existing `ADAPTERS` map. Route `chore_pr` (new value on `IntentionRoute`). `order_horizon` is the yes plus 7200 seconds. `timeout_sec` on that order is 7200. The schema ceiling moves from 3600 to 7200. The default stays 3600.
- The turn works in a worktree, then opens a draft pull request, or stops and says it is blocked. Hub's deliver path reads that result. A pull request moves the card to In review. A block sends one email on the daily letter's notification path and moves the card to Blocked. No second mail account.
- One temporal kind `chore` for the yes and for the close, organ `chores`, so the inner sky draws it and the daily letter's organ roundup has a line. No separate letter. Curiosity's issues letter (issue #5340) stays a different letter.
- Cortex: Prime's existing `make` act is the choice. The carry's existing run act is the work. No new model verb that only renames those.

Columns on the board, in order: Open, Chosen, Working, In review, Blocked, Done. This change fills Open only. The other columns are on the board so the shape is visible, and the board says the turn is not running.

## Files likely to touch

This change: `orion/chores/board.py`, Hub `scripts/chore_routes.py`, `static/js/chores.js`, `templates/index.html`, `scripts/main.py`.

Next change: `orion/schemas/intention.py`, `orion/prime/intention.py`, `orion/prime/intention_sources/chore.py`, `services/orion-mind/app/prime_loop.py`, `services/orion-hub/scripts/intention_order.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `config/integration/organs.yaml`, the daily-letter roundup only if a new organ does not already appear there.

## Non-goals

- A new physiology family. Follow-through of a choice Prime made is already `durable.intention`.
- Juniper pressing a button that assigns a chore. She sorts. Prime chooses.
- A word list of which issues are chores. The board is the open issues.
- Forcing a chore when Prime says no.
- Raising the one-hour cap for promises and project steps.

## Acceptance checks

- With both orders set, the board's first cards are Orion's, in Orion's order, and her order still fills the rest.
- The page can save her order and cannot submit `actor: orion`.
- The payload says `taken_today: false` and `prime_chose: null` until a choice exists.
- The payload names the two-hour budget and says the turn is not running.
- A missing bus still shows the issues and says the order was not saved.

## Recommended next patch

Wire the daily offer into Prime, including `record_orion_rank` (issue #5379), raise the chore turn to two hours, deliver the draft pull request or the one email, and emit the temporal event the sky and the letter already know how to read.
