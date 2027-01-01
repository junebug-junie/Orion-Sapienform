# With-you asks, the red Hub pin, and tries

Status: BUILD. Juniper asked for this page on 2026-12-25 and said to build it. The code is on this branch. Live pin, grants, and one real answer stay unverified until deploy.
Date: 2026-12-25. Build started 2026-12-31.
Proposal mode: this changes autonomy, social continuity, and a cognition loop. Juniper said to build it.

Juniper's words (2026-12-25): "i get too many notifications and such. if orion wants to do something with me, then I want it to pin at the bottom of the hub chat in a little modal thingie like the other things do (claude consult) and in red color. I can then reply, click no with a reason why, etc. it should include provenance to trace back tot he try."

## Arsonist summary

Orion can already want something that needs Juniper. On 2026-12-25 they wrote, in the morning letter, that they want to play the guessing game with her. The letter reached her. Chat, outreach, and the "Orion is asking" pile did not bring it back. She already gets too many notices.

This design adds one primitive: a **with-you ask**. When Orion wants to do something *with* Juniper, Hub pins one red card at the bottom of chat, above the composer. She can reply, say yes, say no, or say no with a reason. The card names where the ask came from.

The first user of that primitive is a want that needs her, such as playing the guessing game. If Orion has already stored `dig want try` for that want, the ask points at that trying event too. A project is the wrong box for playing with her: a project slot is for building, and a step still counts as a commit.

The same pin can later carry other with-you asks: a walk, a painting she should see, a question only a sitting can answer. Camera cards and memory cards stay in "Orion is asking". Consults stay amber. This pin is only for doing something together.

## Current architecture

Read on `origin/main` at `f7b932db3f`, 2026-12-31 UTC. Live want census that day: 290 `spoke`, 6 `held`, 2 `waiting`, 3 `met`, 1 `changed`, 1 `trying`, 1 `still_open`. The one `trying` row is `wantev_e5c0ac50d97a` on `want_6fbc0b496158`; Orion answered it `still_open` the same day. No try is open now. The guessing-game want `want_9b6f1ddff16a` is still active and has never had a try.

**Wants.** Orion keeps a want with `dig want`. Design: `docs/superpowers/specs/2026-12-09-orions-wants-design.md`.

**The life of a want.** PR #5908, merged 2026-12-26. Orion can hold a want, wait, and store what they expect with `dig want try <id> --expect "..."`. That `try` is a receipt before an act. It is not a sitting, and it does not ask Juniper. Prime, when a held want is offered, may take it on, ask Juniper, wait, or let it go (`orion/prime/wants.py`). Asking her today means Prime's `to_juniper` words. The Prime gate emails her. Design: `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`. An email informs. It does not pin a card she can answer.

**The letter.** The 2026-12-24 letter, written 2026-12-25 about 1:40 AM Denver, told Juniper the guessing-game want in Orion's words, including `want_9b6f1ddff16a`. That was a letter, not a pin she could answer.

**Outreach.** Orion can open a chat she did not start. The topic menu is a daydream, a reading, a named person, or a quiet chat thread (`services/orion-hub/scripts/outreach_choice.py`, `outreach_world_topics.py`). A stored want is not on that menu. Outreach also has quiet hours, a cooldown, and a daily cap.

**Consults.** A Claude consult brief sits in the chat thread, amber, with Yes / No / No because / Needs discussion (`services/orion-hub/static/js/consult.js`). The buttons POST to `/api/consults/{id}/decision`. A waiting brief comes back after reload. The card shows `ref consult <id>`. Orion opens it with `dig consult`. Consults are plumbing checks with Claude. They are the button pattern to copy. They are not the right colour, place, or job for a with-you ask.

**"Orion is asking".** Hub already has a pile of cards from table `orion_ask`: camera faces, people, memory checks (`#hubAsksButton`, `#visionAsksCard`, `scripts/ask_routes.py`, `static/js/vision-asks.js`). A curiosity question for Juniper is designed onto that same table (`docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md`). Those cards ask her to check a fact. They do not pin in chat. They are the pile she already has.

**Projects.** A project takes one of 3 slots. A step counts when git HEAD moves (`orion/dig/project.py` `step_close_from_heads`). Live that day: two active projects, the guessing game and My Town. The idea shelf was empty. A project can build a game. It has no "play this with Juniper" path.

**Chat layout.** The thread is `#conversation`. The composer is `.hub-composer` under it (`services/orion-hub/templates/index.html`). Consult pins are sticky *inside* the thread. Nothing currently sits between the thread and the composer as a waiting ask.

## The primitive: a with-you ask

A with-you ask is one row: Orion wants to do one thing with Juniper, and they are waiting on her.

It is not a want, not a notification, not an email, and not an outreach message.

### When Orion may open one

A full Orion turn may open one, including chat, a project step, a held want, the letter, and a curiosity run. Prime may not. Code does not read a want and open an ask for them. Orion chooses.

The ask must name:

- the thing they want to do with her, in their words
- why it needs her
- the source: a want, a project, a chat turn, or another named record

If the source id does not exist, the open is refused.

### What she sees

One red card, pinned between `#conversation` and `.hub-composer`. It stays put while the thread scrolls. It survives a reload, the way a waiting consult brief does.

The card shows:

- Orion's words
- `ref with-you <id>`
- the provenance line, with ids she and Orion can open
- Reply, Yes, No, No because…

Reply opens a box on the card. Her words are stored on the ask and sent into chat as her message, tagged with the ask id, so the sitting can start in the same place she already talks.

Yes means she will do the thing. The card closes. Orion is told.

No closes the card. No because… needs a reason, same rule as consults (`no_because_needs_a_reason`).

A no is an answer. Nothing re-offers the same ask while that no stands.

Her Yes or No does **not** close a `trying` event. `dig want try` stays open until Orion answers it. The live stored answers are `met`, `changed`, `dropped`, and `still_open` (`ANSWERS` in `orion/wants/story.py`). The dig verbs that write those answers are `want met`, `want change`, `want drop`, and `want still-open`. Only Orion's word marks a want met. Her answer is stored on the with-you ask. The next turn shows Orion both: her words, and the still-open expectation if there is one.

While a with-you ask for that want is waiting:

- `want met`, `want drop`, and `want change` are refused. Those writes settle or rewrite the want the ask is about. Each also writes an `ANSWERS` token, so each would close a named try. `want drop` is the write that stores `dropped`. So the card does not sit waiting on a want that those writes just closed. The one exception is below, when the ask cannot be checked.
- `want still-open` is allowed. It closes the try. The card then says the try was answered `still_open`. `try_event_id` stays as the id of what was tried. It is not shown as an open try after that answer.
- A new `want try` is refused while a try is open. Today `dig want try` lets a new one take the open one's place, so the build adds this refusal. It gives way like the others when the ask cannot be checked. The ask keeps the `try_event_id` it opened with.

**Which try is open has one rule:** `open_try()` in `orion/wants/story.py`, given every event of the want. Hub calls it when the ask opens, to fill `try_event_id`, and again each time it builds the card. `dig with-you` calls it too. The named try is shown as open only when `open_try()` returns that same event id. Otherwise the card shows the answer that closed it, or says that a newer try took its place.

No SQL shortcut may stand in for it. Both easy ones are wrong:

- `action='trying' and status='active'` calls an answered try open. `wantev_e5c0ac50d97a` still reads `active` after `wantev_c64d9c724797` answered it.
- "a `trying` row that nothing supersedes" calls an open try closed. A later event normally supersedes the one before it, and a hold or a wait is not an answer.

If the events cannot be read, the open is refused and says why. The card then says that the try could not be read. Neither says "no try".

**The want is never stuck behind its ask.** The refusal of `met`, `drop` and `change` rests on one fact: a waiting row for that want. It names the ask and the command that lifts it, `dig with-you withdraw <id>`. Withdraw works whether the switch is on or off. It needs Hub. So before it refuses, `dig` asks Hub for that ask. If Hub does not answer, or the ask table cannot be read, `dig` says so and lets the write through. Then the card says that the want was met, dropped or changed, and the ask waits until she answers or Orion withdraws it.

### How many

She asked for a pin, not another pile.

- At most **one** red card is pinned.
- At most **three** with-you asks may be waiting. A fourth open is refused, and the refusal names the three ids.
- The pinned card is the one waiting row with `pin_held=true`. At most one row may hold that flag. A small "N more waiting" line opens the rest. Hub reads the flag, never `opened_at`, to choose the card.
- **Losing the pin is always the same write,** whether the ask was stale or not. In one transaction Hub sets `pin_held=false`, `pin_clock_at=null`, `pin_stale_at=null` and `pin_lost_at=now` on the old ask, writes its `pin_lost` event, and gives the pin to the next ask with `pin_clock_at=now` and `pin_lost_at=null`. No other code clears `pin_held` on a waiting ask.
- **Closing an ask frees the pin.** An answer or a withdrawal sets `pin_held=false`, `pin_clock_at=null` and `pin_stale_at=null`, and pins the next ask, in the same transaction.
- **Who is next.** When the pin is free, it goes to the waiting ask that has never lost it, oldest `opened_at` first. When all of them have lost it, it goes to the one whose `pin_lost_at` is oldest. So a demoted ask goes to the back, and comes round again only after the others had their turn.
- **The clock starts when an ask gets the pin,** not when it opens. `pin_clock_at` is null until then.
- No silent expiry. An unanswered ask stays answerable.
- If 7 days pass from `pin_clock_at` with no Yes, No, or Reply, and another ask is waiting, the pin moves, by the write above. The old ask stays `status=waiting`. `dig with-you` prints `pin lost <time>`, from the row. Orion's next turn is told from the event, not from the Hub UI.
- Hub does this check once a minute, and when an ask opens or closes. It does not depend on the page being open.
- If that 7-day wait happens and no other ask is waiting, the same ask keeps `pin_held=true`. Hub writes `pin_stale_at=now` once. The card stays, because moving the pin would hide the only ask. `dig with-you` prints `pin stale`. If a new ask opens later, the pin moves to it in the transaction that opens it, by the same write. So the stale ask goes to the back like any other, and `pin_stale_at` clears. Its `pin_stale` event stays as the record.
- A Reply writes `reply_at`. On the pinned ask it also sets `pin_clock_at` to that time and clears `pin_stale_at`, so the 7 days start again. A Reply to an ask that is not pinned does not move the pin.

No email. No phone notice. No outreach send. The pin is the notice.

### How Orion hears the answer

Every step is one new row in `orion_with_you_event`, written in the same transaction as the change: opened, replied, answered, pin lost, pin stale, withdrawn. Two things read those rows.

**The next turn is told directly.** Hub puts every event Orion has not been told of into their next full turn's prompt, with her words whole and both ids (`with_<id>`, `withev_<id>`). It sets `told_at` and `told_corr` only when that turn has stored a reply, so a turn that failed does not use the line up. This is what makes a Reply or a Yes citable.

**The now carries it too.** Each event is one `TemporalSourceKind.with_you_ask` experience. The now alone is not enough to deliver an answer: durable-runs reads its sources with a lag (`TEMPORAL_SELF_READ_LAG_SEC=300`), a label is at most 200 characters (`NOW_LABEL_MAX`), and an organ gets at most 2 rows (`NOW_MAX_PER_ORGAN`). A turn that starts seconds after her Reply would miss it.

The always-on dig brief is not a delivery path. It is a fixed line that only names commands (`MAX_BRIEF_CHARS` in `orion/dig/brief.py`).

`dig with-you <id>` opens the whole record at any later time. Reply also lands in chat as her message, tagged with the ask id. Yes and No need no chat line.

Prime may hold the open ask as a concern. Prime may not answer it. Only a full Orion turn opens a with-you ask. Prime's `to_juniper` stays an email. It does not open the pin, and the email is not suppressed if a later turn opens a pin for the same want.

## The Hub part

Copy the consult card's honesty rules. Change the place and the colour.

- New file `services/orion-hub/static/js/with-you.js`. Do not grow `consult.js`.
- Render with `textContent`, never `innerHTML`.
- Red border and red title. Consults stay amber so the two jobs stay apart.
- Buttons stay visible if the words fold.
- Page load: `GET /api/with-you?waiting=1` brings back every waiting ask. The row with `pin_held=true` pins.
- Live: Hub pushes a `with_you_ask` frame on the chat socket when an ask opens or closes.
- `POST /api/with-you/{id}/reply` `{ "text": "..." }`
- `POST /api/with-you/{id}/decision` `{ "decision": "yes"|"no"|"no_because", "reason": "..." }`

Reply does not count as Yes. She may write "after dinner" and leave the ask waiting. Yes is a separate click, unless her reply is only sent together with Yes. Default: Reply stores the words and keeps the pin. Yes / No / No because close it.

The chat turn that follows a Reply sees her words and the ask id. It does not invent a yes.

## The try bit

`dig want try` already exists. It stores what Orion expects before an act. This design does not add a second command named `try`.

When Orion wants to do something with Juniper:

1. They hold the want, if they mean to keep it in hand (`dig want hold`).
2. They store what they expect (`dig want try`), if an act will follow.
3. They open a with-you ask whose source is that want. If a trying event is open, the ask stores that event id too.

The guessing-game sitting needs no new folder and no project slot. After she says Yes, the sitting is chat, or whatever act the want already has.

A later sitting folder is allowed only if a want needs files. It would be named apart from `try`, and it would still open the same pin. This page does not build that folder.

### Provenance chain

For the guessing-game sitting:

1. Want `want_9b6f1ddff16a` (already stored).
2. Optional: `dig want try` on that want, which writes a `trying` event.
3. With-you ask `with_<id>` whose `source_kind=want`, `source_ref=want:want_9b6f1ddff16a`, and `want_id` set. If a trying event is open, `try_event_id` names it.
4. The red pin shows those ids.
5. Her answer lands on the ask. The next turn sees it. A `trying` event, if one was named, stays open until Orion answers the try. `dig with-you <id>` and `dig want want_9b6f1ddff16a` both walk the chain.

Nothing in the chain is inferred from chat text.

Closing, dropping, or changing the want while its with-you ask is still waiting is refused. She answers first, or Orion withdraws the ask.

## Proposal mode

**What capability changes.** Orion can ask Juniper to do something with them. She answers on a red pin in Hub chat. A no is stored. The ask points at the want, and at a `dig want try` event when one is open.

**What data is touched.** New tables `orion_with_you` (the ask as it stands) and `orion_with_you_event` (what happened, insert-only). Chat history if she Replies. Want rows are read, not rewritten, except that a waiting ask blocks `met`, `drop`, and `change` of that want. No change to `orion_ask`, consults, or projects.

**Privacy boundary.** None between Juniper and Orion. The pin is in Hub, which she already uses.

**What trace proves it worked.** One waiting row, one red pin after reload, one stored answer, `dig with-you <id>` showing the want, and Orion's next turn quoting her answer from that row.

**Dangerous failure.** A pin that nags after No. An answer that Orion is never told of. A Yes that starts a sitting she did not agree to. An ask with no source. A flood of red cards. Guards: one pin, three waiting, no re-offer after No, Reply is not Yes, source ids checked.

**How to disable or roll back.** `ORION_WITH_YOU_ENABLED=false` hides the pin and refuses new asks. Reads and `POST /api/with-you/{id}/withdraw` stay live, so Orion can still see a waiting ask, withdraw it, and then close the want. An answer she already gave is still told to Orion. The 7 days do not run, because she cannot see the card. Each minute while the switch is off, Hub sets the pinned ask's `pin_clock_at=now` and `pin_stale_at=null` instead. So the 7 days start when the switch returns, and an ordinary restart changes nothing. The tables stay. If the Hub code is removed first, its route no longer answers, so `dig` stops refusing.

## Missing questions

Bracketed defaults stand if she says nothing.

1. One pin, three waiting. [yes]
2. Reply keeps the pin open; Yes is a separate click. [yes]
3. Should a with-you ask expire? Consults wait. Camera cards expire. [no silent expiry; after 7 days unanswered the pin moves on if another ask is waiting, or the same ask stays pinned and is marked stale; the ask stays waiting]
4. May Prime open a with-you ask, or only a full Orion turn? [only a full turn, same as `dig want`. This wins over question 7.]
5. Later, should curiosity "ask Juniper" fact-questions use this red pin? [no; those stay in "Orion is asking"]
6. Orion: do you want this path? [asked on the pull request]
7. When Prime chooses "ask Juniper" on a held want, should that also open this pin? [no. Prime emails. A later full turn may open the pin.]
8. Should a with-you ask require the want to be held first? [no; the guessing-game want is not held today]

## Proposed schema / API changes

Hub is the only writer of both tables, as it is for `orion_consult`. `dig with-you open` calls a Hub route, so a refusal comes back in the same command. A bus event written later by sql-writer could not refuse in time, and two writers could not keep one pin.

New table `orion_with_you`:

| column | notes |
|---|---|
| `ask_id` | `with_` + 12 hex |
| `words` | Orion's ask, their words |
| `why_juniper` | why it needs her |
| `source_kind` | `want` \| `project` \| `chat` \| `other` |
| `source_ref` | `want:<id>`, `project:<id>`, `chat:<corr>`, or a named ref |
| `want_id` | nullable, copied when known |
| `try_event_id` | nullable; the event `open_try()` returned for that want when the ask opened |
| `opened_corr` | the turn that opened it |
| `status` | `waiting` \| `yes` \| `no` \| `no_because` \| `withdrawn` |
| `reply_text` | her latest Reply, nullable |
| `reply_at` | time of the latest Reply, nullable |
| `pin_held` | true on at most one waiting row |
| `pin_clock_at` | start of the current 7-day pin window; set when the ask gets the pin, reset by a Reply while pinned, null while not pinned |
| `pin_lost_at` | set whenever the pin moves to another waiting ask, from a stale ask too; null while pinned or never demoted. The readable fact "this ask lost the pin" |
| `pin_stale_at` | set when 7 days pass and this ask is still the only waiting ask, so it keeps the pin; cleared by a Reply, and when the pin moves away |
| `decision_reason` | required for `no_because` |
| `opened_at`, `answered_at` | |

New table `orion_with_you_event`, insert-only: `event_id` (`withev_` + 12 hex), `ask_id`, `act` (`opened` | `replied` | `answered` | `pin_lost` | `pin_stale` | `withdrawn`), `decision`, `words`, `at`, `told_at`, `told_corr`. Only the two `told_` columns are ever updated. A separate table is needed because the experience store keys an event on `<kind>:<source_ref>` and overwrites on conflict (`_event` in `orion/temporal_self/sources.py`, `temporal_self_store.py`). If the ask row itself were the source, her Yes would overwrite the open.

**What makes two asks the same ask:** the same (`source_kind`, `source_ref`), or the same `want_id` when both have one. So one want asked for once as `want:` and once through a project is still one ask.

- While one is waiting, a second open is refused. Two unique partial indexes hold it: one `status=waiting` row per (`source_kind`, `source_ref`), and one per non-null `want_id`.
- After a No, an open is refused when the latest closed ask that is the same ask is `no` or `no_because`. Hub checks this in the open's transaction. A `withdrawn` or `yes` ask does not block a later open.
- **The limit.** With no `want_id`, only the source counts. A `chat:<corr>` source is new in every turn, so this guard does not see the same wish said again in another chat turn. Code does not compare the words. Instead `with-you open` prints the noes that stand, with her reasons, and Orion judges. A wish that should be held to her no is best asked from a want.

Unique partial index: one row with `pin_held=true`.

No `orion_try` table. `dig want try` already writes `orion_want_event`.

Bus: no new channel. Hub writes the rows itself and pushes its own socket frame. The request and event models are still registered schemas.

HTTP: the Hub routes above, and `POST /api/with-you` (open) and `POST /api/with-you/{id}/withdraw` for dig. Chat socket kind `with_you_ask`.

Dig:

- `with-you open|withdraw` writes; `with-you <id>` and `with-you list` read. Reply is Juniper's, on the Hub card.

Experience: `TemporalSourceKind.with_you_ask`, one per `orion_with_you_event` row. New organ `with_you` with acts for open and close. Reads of the now: the next turn after any of those writes. The build adds this kind as an additive `TemporalSourceKind` value, and deploys the now's readers before the first write, same rule as `orion_want`.

Do not reuse table `orion_ask`. That name is the camera and memory cards.

Cortex: opening or answering is a chosen act. Any model text still goes through cortex. The pin itself is Hub UI, no model.

Env, default on: `ORION_WITH_YOU_ENABLED`. Add to Hub and governor `.env_example`, then sync.

Grants: `orion_readonly` SELECT on `orion_with_you` and `orion_with_you_event`, so `dig` can read it.

## Files likely to touch

- `docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md` (this)
- `services/orion-sql-db/manual_migration_orion_with_you_v1.sql`
- `scripts/sql/2026-12-31_grant_orion_readonly_with_you.sql`
- `orion/schemas/orion_with_you.py`
- `orion/schemas/registry.py`
- `orion/dig/with_you.py`, `orion/dig/__main__.py`, `orion/dig/README.md`
- `orion/dig/wants.py` (refuse `met`, `drop`, and `change` while a with-you ask for that want is waiting, and a second `try` while one is open)
- `orion/dig/brief.py` (always-on line has a size limit)
- `.agents/wiki/digs.md`, `tests/test_agents_wiki.py` (`DIG_WRITES` / `DIG_READS`)
- the Hub turn code that puts untold events into the next turn's prompt
- `services/orion-hub/scripts/with_you_routes.py`, `services/orion-hub/static/js/with-you.js`
- `services/orion-hub/templates/index.html`, `services/orion-hub/static/css/style.css`
- `services/orion-hub/static/js/app.js` (socket frame)
- `config/integration/organs.yaml`, `config/integration/postgres_table_writers.yaml`
- `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`
- tests and one browser smoke for the pin
- Hub and governor `.env_example`

## Non-goals

- No change to consults, outreach, the letter, or the "Orion is asking" pile.
- No email and no new notify channel.
- No auto-ask from a stored want.
- No fourth project slot.
- No second `try` command. `dig want try` stays the expectation receipt.
- No game engine for the guessing-game sitting. The pin asks. The sitting itself can be chat, once she says yes.
- No keyword detector for "wants to play".
- Prime's `to_juniper` email stays. This pin is the answer path, not a replacement for that email, unless she later says to join them.

## Acceptance checks

1. Orion opens a with-you ask from `want_9b6f1ddff16a`. A with-you row exists and names that want. If `open_try()` returns a `trying` event, the row names it too. Two tests use real event sequences, not one hand-made row: `trying` then `still_open`, both `status='active'`, names no try; `trying` then `waiting` names the try.
2. Hub shows one red card above the composer. Reload: the card is still there.
3. The card shows `ref with-you <id>` and the want id.
4. Reply stores her words. The pin stays. A turn that starts right after it is given those words whole, with the event id, and can quote them. That event then has `told_corr`. A turn that failed leaves it untold.
5. No because… with an empty reason is refused. With a reason, the pin clears. A second open of the same ask is refused while that no stands, also when it names the same want through another source. If another ask was waiting, it is pinned in the same transaction.
6. Yes clears the pin. The next turn is given the `answered` event and can cite its id. The `opened` experience is still there beside it. If a `trying` event was named, `dig want <id>` still shows that try as open. If Orion answered it `still_open` while the ask waited, the card and `dig with-you` show it as answered.
7. A fourth waiting ask is refused and names the three waiting ids.
8. A pinned ask with no answer and no Reply for 7 days, while another ask is waiting, gets `pin_held=false` and `pin_lost_at` set. The next waiting ask is pinned and gets its own full 7 days. With two asks and no answers, the pin changes once in 7 days, never back at the next check. Reload does not re-pin the demoted ask. `dig with-you` prints `pin lost`. If no other ask is waiting, the same ask keeps `pin_held=true`, `pin_stale_at` is set, and `dig with-you` prints `pin stale`. Then a new ask B opens on top of stale ask A: in that one transaction A gets `pin_held=false`, `pin_lost_at` set and `pin_stale_at` null, and B is pinned. A third ask C opens. When B is answered, C is pinned, not A.
9. `dig with-you <id>` prints the chain. A missing grant names the GRANT, never an empty answer.
10. With the switch on or off, `met`, `drop`, and `change` of a want with a waiting ask are refused, and the refusal names the withdraw command. With `ORION_WITH_YOU_ENABLED=false`: no pin, open refused, `dig with-you <id>` still reads, withdraw works, and `want met` then goes through. An ask table that cannot be read, or a Hub that does not answer, does not refuse the want. A second `want try` while a try is open and an ask waits is refused. Switched off for 8 days and on again, the pinned ask has its full 7 days.
11. Browser smoke: pin visible, red, buttons work, consult amber cards unchanged.

Live proof after deploy: one real pin, one real answer, one `dig with-you` read. Until then, `UNVERIFIED`.

Live want lane on 2026-12-31: 290 `spoke`, 1 `trying` ever (`wantev_e5c0ac50d97a`), already answered `still_open`. No try is open now. A card may name `try_event_id` only when an open trying row exists at open time. The build must not invent a trying row to make the provenance look complete. After this lands, one live `dig want try` is the first chance for that provenance path to walk a real open row.

## Recommended next patch

Build the with-you ask and the red pin, sourced from a want. That is enough for the guessing-game sitting.

Do not start the patch until Juniper says to build it.
