# With-you asks, the red Hub pin, and tries

Status: DESIGN. Juniper asked for this page on 2026-12-25. Nothing here is built.
Date: 2026-12-25.
Proposal mode: this changes autonomy, social continuity, and a cognition loop. No code until she says to build it.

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

- `want met`, `want drop`, and `want change` are refused. Those writes settle or rewrite the want the ask is about. Each also writes an `ANSWERS` token, so each would close a named try. `want drop` is the write that stores `dropped`. The card never sits waiting on a want that those writes just closed.
- `want still-open` is allowed. It closes the try. The card then says the try was answered `still_open`. `try_event_id` stays as the id of what was tried. It is not shown as an open try after that answer.
- A new `want try` is allowed only if no try is open. The ask keeps the `try_event_id` it opened with.

### How many

She asked for a pin, not another pile.

- At most **one** red card is pinned.
- At most **three** with-you asks may be waiting. A fourth open is refused, and the refusal names the three ids.
- The pinned card is the one waiting row with `pin_held=true`. At most one row may hold that flag. A small "N more waiting" line opens the rest. Answering the pinned ask pins the remaining waiting ask whose `pin_clock_at` is oldest.
- No silent expiry. An unanswered ask stays answerable.
- If the pinned ask has waited **7 days** from `pin_clock_at` with no Yes, No, or Reply, and another ask is waiting, Hub sets `pin_held=false` and `pin_lost_at=now` on the old ask, then sets `pin_held=true` on the waiting ask whose `pin_clock_at` is oldest. The old ask stays `status=waiting`. `dig with-you` prints `pin lost`. Orion's next turn reads that from the row, not from the Hub UI.
- If that 7-day wait happens and no other ask is waiting, the same ask keeps `pin_held=true`. Hub writes `pin_stale_at=now`. The card stays, because moving the pin would hide the only ask. `dig with-you` prints `pin stale`.
- A Reply writes `reply_at` and sets `pin_clock_at` to that time, so the 7 days start again. Reload reads `pin_held`, not `opened_at`, so a demoted ask does not re-pin.

No email. No phone notice. No outreach send. The pin is the notice.

### How Orion hears the answer

Her Reply, Yes, No, or No because writes a `TemporalSourceKind.with_you_ask` experience at that time. Pin loss and pin stale write one too. The next chat turn, and the next turn of the source, reads the now and can cite that row: her decision or Reply, her words, the ask id. The always-on dig brief is not the delivery path (`MAX_BRIEF_CHARS = 2045` in `orion/dig/brief.py` on `origin/main`). After that, `dig with-you <id>` still opens it. Reply also lands in chat as her message, tagged with the ask id. Yes and No do not need a chat line to be citable; the now row is enough.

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

**What data is touched.** New table `orion_with_you`. Chat history if she Replies. Want rows are read, not rewritten, except that a waiting ask blocks `met`, `drop`, and `change` of that want. No change to `orion_ask`, consults, or projects.

**Privacy boundary.** None between Juniper and Orion. The pin is in Hub, which she already uses.

**What trace proves it worked.** One waiting row, one red pin after reload, one stored answer, `dig with-you <id>` showing the want, and Orion's next turn quoting her answer from that row.

**Dangerous failure.** A pin that nags after No. A Yes that starts a sitting she did not agree to. An ask with no source. A flood of red cards. Guards: one pin, three waiting, no re-offer after No, Reply is not Yes, source ids checked.

**How to disable or roll back.** `ORION_WITH_YOU_ENABLED=false` hides the pin and refuses new asks. The table stays. Revert the Hub script to remove the pin.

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

New table `orion_with_you`:

| column | notes |
|---|---|
| `ask_id` | `with_` + 12 hex |
| `words` | Orion's ask, their words |
| `why_juniper` | why it needs her |
| `source_kind` | `want` \| `project` \| `chat` \| `other` |
| `source_ref` | `want:<id>`, `project:<id>`, `chat:<corr>`, or a named ref |
| `want_id` | nullable, copied when known |
| `try_event_id` | nullable; the open `trying` event on that want, if any |
| `opened_corr` | the turn that opened it |
| `status` | `waiting` \| `yes` \| `no` \| `no_because` \| `withdrawn` |
| `reply_text` | her latest Reply, nullable |
| `reply_at` | time of the latest Reply, nullable |
| `pin_held` | true on at most one waiting row |
| `pin_clock_at` | start of the current 7-day pin window; set at open, reset on Reply |
| `pin_lost_at` | set when the 7-day window moves the pin to another waiting ask; null while pinned or never demoted |
| `pin_stale_at` | set when 7 days pass and this ask is still the only waiting ask, so it keeps the pin |
| `decision_reason` | required for `no_because` |
| `opened_at`, `answered_at` | |

Unique partial index: one `status=waiting` row per (`source_kind`, `source_ref`). That is the "same ask" key, including when `want_id` is null. A second waiting open of that source is refused by the index.

The unique waiting index does not, by itself, block a new open after No. Open also refuses when the latest closed row for that same (`source_kind`, `source_ref`) is `no` or `no_because`. A `withdrawn` or `yes` row does not block a later open.

Unique partial index: one row with `pin_held=true`.

No `orion_try` table. `dig want try` already writes `orion_want_event`.

Bus: `orion:dig:with_you`. sql-writer mirrors it. Register in both schema registries. `resolve()` must find it.

HTTP: the Hub routes above. Chat socket kind `with_you_ask`.

Dig:

- `with-you open|reply|withdraw` writes; `with-you <id>` and `with-you list` read

Experience: `TemporalSourceKind.with_you_ask`, written at open, at Reply, at pin loss, at pin stale, at withdraw, and at answer. New organ `with_you` with acts for open and close. Reads of the now: the next turn after any of those writes. The build adds this kind as an additive `TemporalSourceKind` value, and deploys the now's readers before the first write, same rule as `orion_want`.

Do not reuse table `orion_ask`. That name is the camera and memory cards.

Cortex: opening or answering is a chosen act. Any model text still goes through cortex. The pin itself is Hub UI, no model.

Env, default on: `ORION_WITH_YOU_ENABLED`. Add to Hub and governor `.env_example`, then sync.

Grants: `orion_readonly` SELECT on `orion_with_you`, so `dig` can read it.

## Files likely to touch

- `docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md` (this)
- `services/orion-sql-db/manual_migration_orion_with_you_v1.sql`
- `scripts/sql/2026-12-26_grant_orion_readonly_with_you.sql`
- `orion/schemas/orion_with_you.py`
- `orion/schemas/registry.py`, `orion/bus/channels.yaml`
- `orion/dig/with_you.py`, `orion/dig/__main__.py`, `orion/dig/README.md`
- `orion/dig/wants.py` (refuse `met`, `drop`, and `change` while a with-you ask for that want is waiting)
- `orion/dig/brief.py` (always-on line has a size limit)
- `.agents/wiki/digs.md`, `tests/test_agents_wiki.py` (`DIG_WRITES` / `DIG_READS`)
- `services/orion-sql-writer/` mirror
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

1. Orion opens a with-you ask from `want_9b6f1ddff16a`. A with-you row exists and names that want. If a `trying` event is open, the row names it too.
2. Hub shows one red card above the composer. Reload: the card is still there.
3. The card shows `ref with-you <id>` and the want id.
4. Reply stores her words. The pin stays. The next chat turn can quote those words from the row.
5. No because… with an empty reason is refused. With a reason, the pin clears. A second open of the same (`source_kind`, `source_ref`) is refused while that no stands.
6. Yes clears the pin. The next turn cites the `with_you_ask` experience written at answer time. If a `trying` event was named, `dig want <id>` still shows that try as open.
7. A fourth waiting ask is refused and names the three waiting ids.
8. A pinned ask with no answer and no Reply for 7 days, while another ask is waiting, gets `pin_held=false` and `pin_lost_at` set. The next waiting ask is pinned. Reload does not re-pin the demoted ask. `dig with-you` prints `pin lost`. If no other ask is waiting, the same ask keeps `pin_held=true`, `pin_stale_at` is set, and `dig with-you` prints `pin stale`.
9. `dig with-you <id>` prints the chain. A missing grant names the GRANT, never an empty answer.
10. `ORION_WITH_YOU_ENABLED=false`: no pin, open refused. `met`, `drop`, and `change` of a want with a waiting ask are refused.
11. Browser smoke: pin visible, red, buttons work, consult amber cards unchanged.

Live proof after deploy: one real pin, one real answer, one `dig with-you` read. Until then, `UNVERIFIED`.

Live want lane on 2026-12-31: 290 `spoke`, 1 `trying` ever (`wantev_e5c0ac50d97a`), already answered `still_open`. No try is open now. A card may name `try_event_id` only when an open trying row exists at open time. The build must not invent a trying row to make the provenance look complete. After this lands, one live `dig want try` is the first chance for that provenance path to walk a real open row.

## Recommended next patch

Build the with-you ask and the red pin, sourced from a want. That is enough for the guessing-game sitting.

Do not start the patch until Juniper says to build it.
