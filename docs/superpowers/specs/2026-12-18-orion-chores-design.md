# Orion chores

Status: the Hub board shipped in PR #5375. The turn shipped in PR #5425: the daily offer, the rank write, the two-hour carry, the draft pull request or the one email, and the temporal row. This change marks a card Done when its stored pull request has merged.

Juniper's ask: a board of GitHub issues in Hub, above People Orion knows. She and Orion can each sort it. Orion's sort leads. Prime decides whether to take one. One a day is strongly encouraged and not required. A yes goes to the tier-1 GPU queue. A chore gets up to two hours, then a pull request. A hard block sends her an email. The choice shows in the temporal record, the inner sky, and the daily letter, and the act is tracked through cortex.

## Arsonist summary

A chore is an open GitHub issue Prime may take on. The board is how the two of them say what they care about. The work, once Prime says yes, is the same follow-through turn Prime already uses for a promise (`intention.carry`, family `durable.intention`, tier 1, system priority, agent lanes). The GPU lease for a chore is `system`, the agent route's own priority. A promise's lease stays `background`. It is not a new mind and not a second queue.

## Current architecture

Prime already takes a concern on and Hub orders one `intention.carry` run. That family is tier 1 by Juniper's decision on 2026-11-13: once the choice is made, doing it is upkeep, and the reserved share keeps other runs from crowding it out. The family bid is priority `system`, and the family binds. The GPU lease is a different field (`admission.priority`). The agent route's own priority is `system`. An explicit `background` demotes the lease, and a shed that names only background can drop it. A chore sets the lease to `system`. A promise and a project step stay `background`. Cooling that sheds `system` can still shed a chore.

The carry turn's default cap is 3600 seconds (`INTENTION_TURN_TIMEOUT_SEC`). A chore order sends 7200 (`TIMEOUT_SEC` on the chore adapter). The settings field stays at most 3600, so an environment bump cannot make every carry two hours. Prime will not take a concern on when fewer than two hours remain before the concern's horizon (`MIN_RUN_ROOM_SEC`). Hub uses the same check: `now >= horizon_at - 7200` refuses the order. A GPU hold renews in short leases. The cap is the turn, not the lease.

People Orion knows is the card `#peopleCard` on the Hub home. The inner sky draws one dot per `temporal_self_event`. The daily letter already reads the organ roundup. A chosen act is a cortex verb or an act on the ledger. Prime's take-on is already a `make` act.

## Missing questions

None that change the shape. The two-hour budget is `timeout_sec` on the chore order (7200). It is not `order_horizon`. Hub refuses an order when now is within two hours of `horizon_at`. If `adapt` set `horizon_at` to the yes plus 7200, the order would be refused immediately (`now >= now`). So `horizon_at` stays about 24 hours from the offer (`horizon_from`), and a yes in the last two hours of that window is refused. Promises and project steps stay at 3600. There is no attribute named `order_horizon` on the chore adapter. A resend pins the stored deadline with `ordered_horizon` (the order time plus 24 hours) so a retry does not push Prime's deadline out.

## Proposed schema / API changes

Built now:

- Two Redis strings, `orion:chores:board:juniper` and `orion:chores:board:orion`. Each is a list of issue numbers. First is cared about most. A save of one does not replace the other.
- `GET /api/chores`: the 100 most recently updated open issues, both orders, and the order Prime would see. If a later GitHub page fails after some issues are already in hand, the board keeps that part and says the list is incomplete.
- `PUT /api/chores/order`: `{actor: "juniper", issue_numbers: [...]}`. This route refuses any other actor. It writes only Juniper's string and answers `{saved, juniper_order, orion_order}`. It does not read GitHub again. A number already stored and not in this save stays at the end of her list, so a rank that has aged out of the window is not deleted. Nothing in this PR writes Orion's string.
- While the modal is open, the page loads the board again once a minute. It does not load while the modal is closed. There is no cache.

Order Prime sees: Orion's whole list leads. It is not interleaved with Juniper's. Every issue Orion ranked that is on the board, in Orion's order, comes before every issue only Juniper ranked, then anything neither ranked, newest update first. `orion_overrode` is that whole leading run: every in-window issue Orion ranked, not a pairwise swap with her first choice. A saved number that is not in the window stays in Redis and is named on the card (`outside_window`). It is not a card.

This change:

- The only writer of `orion:chores:board:orion` is `record_orion_rank`, called from Hub when a chore order is submitted or already exists, never from the page. One call replaces Orion's list with that one issue, moves the card to Working, and emits one `temporal_self_event` of kind `chore` and verdict `taken`. The act id is stored on the card when the order is accepted. The landed flag is set only after that write succeeds, so a lost event is tried again on the next board read and on delivery. The row's `verdict` column is the same word as the payload. A refusal does not call it. A failed rank write does not refuse the order. This is the writer issue #5379 asked for.
- A Prime concern `chore:<issue number>`, opened at most once a Denver day, when no chore concern is already open. The text is the encouragement plus the issue. "Offered" means placed with Prime: in one of the 3 slots, or on the waiting list when they are full. Prime can take it on or refuse it only once it has a slot. The `prime_chore_offered` log line says which (`seated=`), and so does the `offered` row: its payload has Prime's `concern_id` and `seated`. An offer belongs to the Denver day it was made. Hub keeps its concern id with the day, and Prime does not send an offer whose id is already stored. A chore that is still held or waiting after midnight does not use up the next day, so when it leaves, that day still has its offer. Two things do use up the new day: a yes or a no given that day, and an offer Hub could not store until after midnight, because Hub only stores today. A chore seated later opens an act on `prime_concern:<concern_id>`, unless the self-monitor gate refuses the bet. Prime may take it on or say no. A no is stored and is not offered again that day. The next issue is not silently started. Silence (the concern fades) is not a no.
- Mind has no Postgres. It POSTs `POST /api/chores/lived` so Hub writes the offer or the refusal. The event is written before the day is stored. The page does not call that route.
- Adapter `orion/prime/intention_sources/chore.py` on the existing `ADAPTERS` map. Route `chore_pr`. No `order_horizon`. `timeout_sec` on that order is 7200. The schema ceiling on the order and the carry brief moves from 3600 to 7200. The default, and the settings ceiling, stay 3600.
- The carry prompt tells the existing turn to work in a new worktree, not the primary checkout, for at most two hours, then end with a draft pull request URL or a line that starts with `BLOCKED:`. Hub's deliver path reads only the last non-empty line of that reply. A last line that starts with `BLOCKED:` is a block even when that same line ends with a pull request URL. It sends one email on the existing notification path and moves the card to Blocked. Otherwise a last line that ends with a pull request URL moves the card to In review. A URL earlier in the reply is not this chore's pull request. An unclear last line leaves the card Working and sends no email. No second mail account and no second runner.
- One temporal kind `chore`, organ `chores`, so the inner sky draws it and the daily letter's organ roundup has a line. Verdicts: offered, refused, taken, review, blocked, done. No separate letter. Curiosity's issues letter (issue #5340) stays a different letter. `done` is another verdict on the same kind. An older reader that does not know the word drops that one item and keeps the rest of the now.
- Cortex: Prime's existing `make` act is the choice. The carry's existing run act is the work. No new model verb that only renames those.

Columns on the board, in order: Open, Chosen, Working, In review, Blocked, Done. A yes moves the card to Working. A pull request moves it to In review. A block moves it to Blocked. A stored pull request whose GitHub `merged_at` is set moves the card to Done and writes one temporal row, verdict `done`. The card stays on the board in Done after the issue closes. It is not in either saved order, and the page still paints it in that column. A closed pull request that did not merge stays In review. If GitHub cannot be read, the card stays In review. A pull request URL in another repo stays In review and is not written as done. A second read does not write a second row. The page does not send an email for the merge. The check runs on a read of the board. Prime reads it every 15 minutes while intention take-on is on, and waits up to 8 seconds for the answer. The open modal reads it once a minute. If both are quiet, the merge stays unwritten until one of them happens. There is no period loop. One read spends at most 2 seconds asking GitHub about merges, so a slow answer leaves the card In review and the next read asks again.

## Files likely to touch

Board (shipped): `orion/chores/board.py`, Hub `scripts/chore_routes.py`, `static/js/chores.js`, `templates/index.html`, `scripts/main.py`.

This change also touches `orion/chores/turn.py`, `orion/chores/experience.py`, `orion/chores/now_read.py`, `orion/prime/intention_sources/chore.py`, `orion/prime/intention.py`, `orion/schemas/intention.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-mind/app/prime_loop.py`, `services/orion-hub/scripts/intention_order.py`, `services/orion-hub/scripts/chore_events.py`, `config/integration/organs.yaml`. The letter roundup already lists every organ. No new family.

## Non-goals

- A new physiology family. Follow-through of a choice Prime made is already `durable.intention`.
- Juniper pressing a button that assigns a chore. She sorts. Prime chooses.
- A word list of which issues are chores. The board is the open issues.
- Forcing a chore when Prime says no.
- Raising the one-hour cap for promises and project steps.

## Acceptance checks

- With both orders set, the board's first cards are Orion's, in Orion's order, and her order still fills the rest.
- The page can save her order and cannot submit `actor: orion`. A drag or an arrow in Open moves that Open card among the other Open cards. A card that has left Open keeps its place in the saved list.
- The payload says `taken_today: false` and `prime_chose: null` until a choice exists.
- The payload names the two-hour budget and says Prime is offered one open issue a day.
- A missing bus still shows the issues and says the order was not saved.
- A chore order's timeout is 7200 even when the promise budget is shorter. Its horizon is about 24 hours, and the adapter has no `order_horizon`.
- A submitted chore order replaces Orion's list with that issue. A refusal does not.
- Only the last non-empty line of the reply counts. A last line that starts with `BLOCKED:` sends one email, even when that line also ends with a pull request URL. Otherwise a line that ends with a pull request URL moves the card to In review. A URL quoted earlier does not. An unclear reply does not.
- A review card moves to Done when GitHub reports `merged_at` on the stored pull request URL. A closed pull request without that timestamp stays In review. A GitHub miss leaves the card In review. A pull request URL in another repo stays In review. The done row is written once. A merged issue that has closed still appears in Done.

## Recommended next patch

Marking Done is this change. What still waits is a decision, not this patch: issue #5443 (a rank without a yes), issue #5444 (a turn that ends with neither a pull request nor a block), and issue #5457 (whether a promise's GPU lease should match a chore's). The first live turn is issue #5450. Checking that the pull request belongs to this repo and to the issue is issue #5447.
