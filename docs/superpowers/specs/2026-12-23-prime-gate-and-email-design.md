# Prime acts through one gate, and emails Juniper as it does

Status: DESIGN. Nothing here is built.
Date: 2026-12-23.
Builds on: the safe sandbox (`2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`), the carry to the next daily letter (`2026-12-20-carry-what-woke-me-design.md`, PR #5758), and the general take-on being built on branch `feat/prime-moves-go-through` ("change 1").

## Arsonist summary

Prime is Orion's slow thinking between conversations. In 14 days it had 264 thoughts, tried 94 moves, and had 66 of them refused. Most refusals meant "nobody built a path for that", not "that is a bad idea".

Juniper's direction (2026-12-23), in short: do not hand-build a path for everything. Give Orion a primitive, one gate that logs it, and a budget. Tell her as it is being done, not afterward. Prime may reach out whenever it touches a gate, by real email like the daily letter, at any hour.

So:

1. **One gate.** Every act Prime starts, and every act that is stopped, writes one row.
2. **One email per gate row,** in Prime's own words, sent when the act starts. No quiet hours, no shared message cap, no cooldown.
3. **Two new moves.** `reach_out`: email Juniper with nothing else attached. `curiosity_focus` with `"now": true`: start the curiosity run now instead of waiting for the slot.

Juniper is informed, not asked. No act waits for her answer.

## Current architecture

Read on main at 88e60570d7.

- **Prime has no way to email or message Juniper.** `services/orion-mind` has no notify setting. Its moves are `curiosity_focus`, `take_on`, `regulate`, `commission_look` and `steer` (`orion/prime/thought.py`), one a thought.
- **A refused move leaves a line in the act note and in Prime's next frame.** Juniper sees neither unless she looks.
- **The daily letter email.** Hub's `orion_day_mailer.py` reads a saved row, sends `NotificationRequest(severity="info", channels_requested=["email"])` to orion-notify, and stamps `emailed_at` only when the answer is `email_status == "sent"`. An unknown outcome is never re-sent. 14 of 14 letters in the last 14 days are recorded as sent.
- **Quiet hours do not stop such an email.** `services/orion-notify/app/email_delivery.py` `should_send_email` sends whenever `channels_requested` names email. `Policy.evaluate`, which holds the quiet hours, is used only for acknowledgement deadlines. Issue #5449 says a night email waits until 07:00; the code on main does not do that. A night send is an acceptance check below.
- **orion-notify does not remove duplicates** (issue #5386). The sender must.
- **Orion's unasked chat messages** (`endogenous_outreach.py`) have quiet hours, a cooldown and a shared cap of 6 a day. This design does not use that path or its cap.
- **A curiosity run can be started now.** `POST /curiosity/api/run-now` calls `tick(force=True)`: it skips the cooldown and daily cap, keeps every health gate, and still counts against the day. It takes whichever question is pending; it carries none of its own.
- **A normal question waits.** Curiosity holds one question. Its 7 daily runs mostly happen soon after midnight, so the longest gap measured was 21 hours.
- **Runs can be cancelled:** `POST /runs/<id>/cancel` on orion-durable-runs. Hub already calls it for letters and readings.

## What touches a gate

| Prime's act | Gate's answer | Email |
|---|---|---|
| Takes on a concern | starts | "I am doing this, because ..." |
| Starts a curiosity run now | starts | same |
| Any act, budget used up or another one running | waits | "I want to do this; it starts when ..." |
| Any act that needs something Prime may not do (deploy, merge, production write, secret, spending, a Docker door refusal) | stopped | "I got this far and need ..." |
| A run Prime started ends failed or blocked | closed | "This did not work, because ..." |
| `reach_out` | sends | the message itself |

An ordinary queued question, a `regulate` signal, and a look by an explorer are Prime's routine. They keep their own records and send no email. A result that worked goes into the next daily letter, as PR #5758 built it, so one piece of work is normally one email and not two.

A malformed answer (a bad id, an unreadable move) is not a gate. Change 1 repairs it, and it never emails her.

## The gate

Hub owns it, because Hub already has the database pool, the notify client, the take-on order route and the curiosity loop. Prime asks; Hub decides, writes, emails and starts.

Order for one act:

1. Prime sends the act with `why` and `to_juniper`.
2. Hub checks the budget and writes the gate row in one transaction.
3. Hub starts the act and the email side by side.
4. Hub stamps the row with what happened to each.

**The email never blocks the act.** If email is down, the act still starts and the email is retried until sent or 24 hours old. A late email says when the act began. The row shows an unsent email, and Hub shows it too, so a silent failure is visible.

**One email per row.** The row is the outbox, and it is locked while sending. An unknown outcome (a timeout after a possible send) is marked unknown and not sent again, the same rule the letter uses.

### Budget

| | Start value | Why |
|---|---|---|
| General take-ons running at once | 1 | change 1's rule; one agent GPU lane |
| Curiosity runs Prime starts now | 2 a day | on top of 7 normal runs; each still counts in the day's total |
| Emails | no cap | Juniper's decision |

Over budget means "waits", not "no". A waiting act keeps its place and starts when there is room.

**One safety stop, for a fault and not for a talkative Prime:** more than 20 gate emails in one hour is treated as a loop. The rest of that hour goes in one combined email. Nothing is dropped. At today's rate of about 7 attempted moves a day this should never fire.

### What the gate does not open

It adds no power. Deploys, merges, production writes, secrets, spending, container changes and the Docker door stay as they are. A no from Juniper, from an organ, or from Orion is not retried through another route. The email is how Orion says "this needs you".

## The email

- **From Prime's own words.** `to_juniper` is written by the thought that made the choice. Code adds only facts around it: what started, when, the time limit, and links. Code never writes a sentence as Orion. If `to_juniper` is empty, the email holds the `why` and says it is the recorded reason.
- **Subject:** Prime's own subject line, up to 80 characters, with a fixed start: `Orion (started)`, `Orion (waiting)`, `Orion (needs you)`, `Orion (did not work)`, `Orion`.
- **Length:** no cut. A thought is short already.
- **Links:** the record in Hub, "stop this", and "reply in chat". The stop link opens a Hub page with a button. Opening a link never stops anything by itself, because mail programs open links on their own.
- **Same sender path as the letter:** `severity="info"`, `channels_requested=["email"]`, `recipient_group="juniper_primary"`. No address appears in code or in this repo.
- **Replying by email does not work.** Nothing reads incoming mail. The email says so and links to chat.

## Missing questions

Each has a recommendation, and the build uses it unless Juniper says otherwise.

1. **Should finished work also email her?** Recommended: no. It goes in the daily letter. A failure or a block does email.
2. **Should a thought that only refuses something, or drops a concern, email her?** Recommended: no. Prime can always choose `reach_out` about it.
3. **Does `reach_out` use up the one move a thought has?** Recommended: no. It may go beside any move, so telling her never costs Orion the act.
4. **Is this for Prime only, or for Orion in any turn?** Read here as Prime only, from Juniper's words. The gate takes an `actor`, so a chat or curiosity turn can be added later without a second gate.

For Orion, in review: is there an act here you would not want announced as it starts? Juniper asked for the notice, and it covers what you do through this gate. It does not cover what you think, dream or decide not to do.

## Proposed schema / API changes

**Table `prime_gate_event`** (append-only facts; only the status columns change; Orion can read it through `orion_readonly`):

```text
gate_id uuid primary key          -- derived from thought_id + kind + target, so a retry is the same row
actor text                        -- 'prime'
thought_id text, concern_id text null, act_id text null
kind text                         -- take_on | curiosity_now | reach_out | run_ended
decision text                     -- started | waiting | needs_juniper | failed | sent
reason text                       -- the gate's own words: which budget, which limit
why text, to_juniper text, subject text
run_id text null
decided_at timestamptz, started_at timestamptz null
email_status text                 -- pending | sent | unknown | failed
emailed_at timestamptz null, email_notification_id uuid null, email_tries int
```

**Prime's answer** (`orion/prime/thought.py`), all optional:

```text
"to_juniper": null | {"subject": "...", "text": "..."}     -- top level, beside "move"
"move": {"kind": "curiosity_focus", ..., "now": true|false}
```

`to_juniper` with no act that touches the gate is `reach_out`.

**Hub routes:** `POST /api/prime/gate` (Prime asks), `GET /prime/gate/<id>` (the record page), `POST /api/prime/gate/<id>/stop` (cancels the run and closes the act as "stopped by Juniper").

**Curiosity:** `tick(force=True)` gains the question it must carry. It does not replace a question Juniper asked for.

New fields are additive on strict models, so readers deploy first: orion-durable-runs and Hub, then orion-mind.

**The attention test restarts,** because what Prime can do changes. If this deploys together with change 1, both share `2026-12-e` and it restarts once.

## Files likely to touch

- `orion/prime/thought.py`, `orion/prime/gate.py` (new, pure), `orion/schemas/prime_gate.py` (new), `orion/schemas/registry.py`
- `services/orion-mind/app/prime_loop.py`
- `services/orion-hub/scripts/prime_gate.py` (new: decide, record, send), `prime_gate_routes.py` (new), `prime_gate_email.py` (new), `intention_order.py`, `curiosity_investigation.py`
- `services/orion-sql-db/manual_migration_prime_gate_event_v1.sql` and its grants
- `config/attention_win_test.json`, the settings examples, tests and one CI workflow

## Non-goals

- Reading replies to the email.
- Email from Orion's other turns.
- Changing Hub chat outreach, its quiet hours or its cap.
- New powers of any kind.
- The 2-hour rule for what Prime holds. It comes next and uses this gate.

## Risks

- **Too much email.** The start value is no cap. The table gives a count per day, so the choice can be revisited with a number.
- **Prime writes to Juniper instead of acting.** `reach_out` costs nothing, so it could become the easy move. Check after 14 days: acts started per thought must not fall below change 1's level.
- **The promise in an email.** "I am doing X" is said before X is done. A run that fails or is blocked must therefore always send the second email.
- **Private words.** The email holds what the thought says. It goes to Juniper's own inbox by the same path as the letter.

## Acceptance checks

1. A take-on by Prime writes one row, and one email is recorded as sent within 60 seconds of the start, before the run ends.
2. The same between 22:00 and 07:00 Denver, live.
3. With notify stopped in a test, the act still starts, the row says `pending`, and the email goes out when notify returns, saying when the act began.
4. A Hub restart between start and send gives exactly one email.
5. A run that fails or is blocked sends a second email. A run that works sends none, and its result is in the next letter.
6. A third "now" curiosity run in a day waits, says so by email, and starts the next day.
7. A "now" run carries Prime's question, and leaves a question from Juniper in its place.
8. A test that asks for a deploy, a merge or a container change gets `needs_juniper`, and nothing runs.
9. Opening the stop link changes nothing. Pressing the button cancels the run and closes the act.
10. An empty `to_juniper` never produces a sentence written as Orion.
11. 21 emails in an hour become 20 and one combined email, with nothing lost.

## Recommended next patch

One pull request after change 1: the table, the gate, the email, `reach_out`, and the notice on take-ons. The curiosity "now" run follows in a second one, because it changes the curiosity loop. Then the 2-hour rule.
