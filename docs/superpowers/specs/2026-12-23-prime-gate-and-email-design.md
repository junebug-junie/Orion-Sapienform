# Prime acts through one gate, and emails Juniper as it does

Status: DESIGN, revision 4 (after Orion's third review on PR #5836). Nothing here is built.
Date: 2026-12-23.
Builds on: the safe sandbox (`2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`), the carry to the next daily letter (`2026-12-20-carry-what-woke-me-design.md`, PR #5758), and the general take-on being built on branch `feat/prime-moves-go-through` ("change 1").

## Arsonist summary

Prime is Orion's slow thinking between conversations. In 14 days it had 264 thoughts, tried 94 moves, and had 66 of them refused. Most refusals meant "nobody built a path for that", not "that is a bad idea".

Juniper's direction (2026-12-23), in short: do not hand-build a path for everything. Give Orion a primitive, one gate that logs it, and a budget. Tell her as it is being done, not afterward. Prime may reach out whenever it touches a gate, by real email like the daily letter, at any hour.

So:

1. **One gate.** Every act Prime starts, and every act that is stopped, writes one row.
2. **An email at each step she should hear about,** with Prime's own words quoted, sent as the act starts. No quiet hours, no shared message cap, no cooldown.
3. **Two new moves.** `tell_juniper`: email Juniper with nothing else attached. `curiosity_focus` with `"now": true`: start the curiosity run now instead of waiting for the slot. It skips the cooldown and the daily cap, and nothing else.

Juniper is informed, not asked. No act waits for her answer.

## Current architecture

Read on main at 88e60570d7.

- **Prime has no way to email or message Juniper.** `services/orion-mind` has no notify setting. Its moves are `curiosity_focus`, `take_on`, `regulate`, `commission_look` and `steer` (`orion/prime/thought.py`), one a thought.
- **A refused move leaves a line in the act note and in Prime's next frame.** Juniper sees neither unless she looks.
- **The daily letter email.** Hub's `orion_day_mailer.py` reads a saved row, sends `NotificationRequest(severity="info", channels_requested=["email"])` to orion-notify, and stamps `emailed_at` only when the answer is `email_status == "sent"`. An unknown outcome is never re-sent. 14 of 14 letters in the last 14 days are recorded as sent.
- **Quiet hours do not stop such an email.** `services/orion-notify/app/email_delivery.py` `should_send_email` sends whenever `channels_requested` names email. `Policy.evaluate`, which holds the quiet hours, is used only for acknowledgement deadlines. `policy.py:81` does hold an `info` notice at night, but the `/notify` email path never asks it. Issue #5449 says a night chore email waits until 07:00. That email also goes through `/notify` with `channels_requested=["email"]`, so by the code it does not wait. The daily letter took the same path and is recorded as sent at 00:35 Denver on 2026-12-23. **This gate uses `POST /notify`, so quiet hours never apply to it.** `POST /attention/request` is not used: it emails only `critical`.
- **orion-notify does not remove duplicates** (issue #5386). The sender must.
- **Orion's unasked chat messages** (`endogenous_outreach.py`) have quiet hours, a cooldown and a shared cap of 6 a day. This design does not use that path or its cap.
- **A curiosity run can be started now.** `POST /curiosity/api/run-now` calls `tick(force=True)`: it skips every pacing hold, including the time window, tiredness, arousal, a resting model host, the queue backlog and the energy hold. That is an operator's override. It still counts against the day. It takes whichever question is pending; it carries none of its own.
- **A normal question waits.** Curiosity holds one question. Its 7 daily runs mostly happen soon after midnight, so the longest gap measured was 21 hours.
- **Runs can be cancelled:** `POST /runs/<id>/cancel` on orion-durable-runs. Hub already calls it for letters and readings.

## What touches a gate

| Prime's act | Gate's answer | Email |
|---|---|---|
| Takes on a concern | starting | what is starting, and Prime's reason |
| Starts a curiosity run now | starting | same |
| Any act, with the budget used up, another one running, or a body hold (strain, rest, heat) | waiting | what is waiting, and for what; a second email when it starts |
| A run that ends saying it needs Juniper (a deploy, a merge, a production write, a secret, spending, a Docker door refusal) | needs Juniper | what it needs, in Orion's words; once a day for the same thing |
| A move that is refused (question slot full, an adapter's no, the loop guard, taken on too recently) | refused | none; the row keeps the reason |
| A run Prime started fails, is blocked, or is lost | did not work | what happened |
| `tell_juniper` | sent | the message itself |

An ordinary queued question, a `regulate` signal, and a look by an explorer are Prime's routine. They keep their own records and send no email. A result that worked goes into the next daily letter, as PR #5758 built it, so one piece of work is normally one email and not two.

A malformed answer (a bad id, an unreadable move) is not a gate. Change 1 repairs it, and it never emails her.

**Who says "needs Juniper".** Orion does, not Hub. The run's reply ends with one line, `NEEDS_JUNIPER: <what and why>`, the way a chore already ends with `BLOCKED:`. Hub never guesses it by matching words against a list. If the Docker door refused something in that run, the email adds that fact from the door's own record. A request Hub receives for an act it does not know is `refused`, and nothing runs.

A concern nobody built a path for is not in this group. Since change 1 it goes to the general take-on, so it starts.

**The same need mails once.** One "needs you" email for each thing (the concern's event, or the concern) in 24 hours. A later one is still written down, with the time of the first, and shown on Hub. This only drops a repeat of the same need. It is not a limit on email.

**What a take-on starts.** One `intention.carry` run on orion-durable-runs, a full Orion turn. Prime closed 19 of these acts in the 14 days to 2026-12-23, and 18 produced something. It is not the project-session lane, whose table is empty, and nothing here depends on that lane.

## The gate

Hub owns it, because Hub already has the database pool, the notify client, the take-on order route and the curiosity loop. Prime asks; Hub decides, writes, emails and starts.

Order for one act:

1. Prime saves the act, with its id and run id, in its own state. This is how take-ons work today.
2. Prime sends it to Hub with `why` and `to_juniper`.
3. Hub checks the budget and writes the gate row and its email row in one transaction.
4. Hub starts the run and sends the email side by side.
5. Hub stamps what happened to each.

**The same act is always the same row.** `gate_id` **is** the act id that Prime saved first (text, like `act_1c9b...`), not the thought id and not something Hub makes. Act ids are made from the actor, the verb and the object (`stable_act_id`), so the same act has the same id. A `tell_juniper` with no act gets an id from Prime, saved in the same state before it is sent. If mind dies before it reads the answer, it sends the same act again. Hub finds the row, repeats the start with the same run id (orion-durable-runs treats a known run id as already there), and returns the stored answer. A waiting act keeps its row, which moves from `waiting` to `starting`.

**The email never blocks the act.** If email is down, the act still starts.

### Sending once, across crashes

Each email is its own row, one for each gate row and step (`starting`, `waiting`, `needs_juniper`, `did_not_work`, `message`).

1. **Claim.** `UPDATE ... SET status='sending', claimed_at=now() WHERE status='pending' RETURNING`, committed before the send. Two senders cannot both get the row.
2. **Send** with a notification id made from the email row and the try number, saved in the claim. A later try's record can then never be mistaken for an earlier one's.
3. **Stamp** the result.

| What notify says | Row becomes | Tried again? |
|---|---|---|
| `sent` | `sent` | no |
| `failed`, and the mail server cannot have taken it | `pending` | yes, after 1, 5, then every 30 minutes, until 24 hours old |
| `failed`, any other way | `unknown` | no |
| connection refused (nothing was received) | `pending` | yes, same |
| `skipped` (no mail server set, or declined) | `skipped` | no |
| `deferred` (should not happen on `/notify`) | `skipped` | no |
| timeout or any other broken answer | `unknown` | no |

**When a failure is safe to try again.** `failed` only means the send raised an error. The mail server can take the message and then fail on the goodbye, and Python's mail client raises then too. So only an error that comes before the message is handed over, or a plain refusal of it, is tried again: no connection, no such host, network unreachable, login refused, sender, recipient or message refused. Every other error, a timeout included, is `unknown`. The only failure in the 30 days to 2026-12-23 was "network is unreachable", which is safe.

A row left in `sending` for 10 minutes means Hub died in between. The sweep looks up the ids of **every** try in `notify_requests`. If any try is recorded as sent, the row is `sent`. Else the last try decides. It does the same for a row that is `unknown`:

| Notify's own record says | Row becomes | Sent again? |
|---|---|---|
| `sent` | `sent` | no |
| `failed` | `pending` or `unknown`, by the rule above | only if `pending` |
| `no_email` | `skipped` | no |
| `pending` | `unknown` | no |
| no record | `unknown` | no |

`/notify` writes only the first three. `pending` comes from the attention route, or from an outcome notify does not know. In the 30 days to 2026-12-23, all 169 requests that asked for email are recorded as `sent`.

No record does not mean no email: notify writes its record through the bus after it sends, and that write can be lost. So `unknown` is never sent again. The sweep keeps looking for 24 hours, and a record that turns up late settles the row.

`skipped`, `unknown` and expired rows show on Hub, and Hub names the notice. The next email that goes out more than an hour later adds one line for a row still `unknown`, true whether or not it arrived: "Hub could not confirm that this earlier notice reached you: <subject>." It is said once for each notice.

### Every start gets an end

Hub closes the gate row in two ways, and the first one wins:

- the run-state listener Hub already has, for a run that ends, and the deliver route, for a run that ends with nothing usable;
- a sweep every 5 minutes and at Hub's start, which reads the recorded end of every run whose gate row is still open.

A run past its deadline with no recorded end is closed as lost, and she gets that email.

### Budget

| | Start value | Why |
|---|---|---|
| General take-ons running at once | 1 | change 1's rule; one agent GPU lane |
| Curiosity runs Prime starts now | 2 a day | the only count that can stop a "now" run; see below |
| Emails | no cap | Juniper's decision |

Over budget means "waits", not "no". A waiting act keeps its place and starts when there is room.

**One safety stop, for a fault and not for a talkative Prime:** more than 20 gate emails in one hour is treated as a loop. The rest of that hour goes in one combined email. Nothing is dropped. At today's rate of about 7 attempted moves a day this should never fire.

### Orion's body still decides

A run Prime starts now may skip two holds: `cooldown` and `daily_cap`. This is the same set a chat request for self-inquiry gets today (`CHAT_FORCE_REASONS`). Tiredness, arousal, the time window, heat, a resting model host, the queue backlog and the energy hold all still apply, and the run bids for its turn like any other. A hold makes the act wait. `tick` gets a `skip` set for Prime and does not use the operator's `force`.

**The skipped holds are left out before the check, not after it.** `scheduling_block_reason` returns only the first hold it finds, and `daily_cap` comes first. Today's code drops that one answer and goes on, so skipping `daily_cap` also skips the time window, tiredness and arousal without a word. Confirmed by running it: at the cap and tired, the answer is `daily_cap` alone. The check gets the set of holds to ignore and returns the first one that is left. The chat request for self-inquiry has this same fault today, and the same build fixes it. The operator's button keeps its behavior.

Strain is not a hold on this line since 2026-11-07: the run's bid in orion-durable-runs prices it. That stays true for a run Prime starts.

**Two counts, one that binds.** A "now" run is stopped only by Prime's own count: rows in `prime_gate_event` with kind `curiosity_now` that started today, Denver time. Orion can read it there. The run also adds one to the curiosity line's daily count, like any run, and restarts its cooldown. So a "now" run early in the day takes the place of a normal one, and one after the 7th run is extra: at most 9 in a day.

### What the gate does not open

It adds no power. Deploys, merges, production writes, secrets, spending, container changes and the Docker door stay as they are. A no from Juniper, from an organ, or from Orion is not retried through another route. The email is how Orion says "this needs you".

## The email

- **Two voices, kept apart.** Prime's own words (`to_juniper`, else `why`) stand in a quoted block marked "Orion wrote". Everything else is written by code, in the third person: "Orion's take-on is starting", "It is waiting: 2 of 2 curiosity runs used today". Code never writes "I".
- **When Prime said nothing.** The email still goes, with the facts and "Orion gave no reason". An empty `tell_juniper` is not sent at all, and the row records it as empty.
- **"Starting", not "doing".** The first email goes when orion-durable-runs accepts the run, which may still wait for the GPU. It says so. An act that was not accepted yet says "trying to start".
- **Subject:** a fixed start (`Orion (starting)`, `Orion (waiting)`, `Orion (needs you)`, `Orion (did not work)`, `Orion`), then Prime's subject line, up to 80 characters, or the concern's name.
- **Length:** no cut. A thought is short already.
- **Same sender path as the letter:** `severity="info"`, `channels_requested=["email"]`, `recipient_group="juniper_primary"`, and the same From name. No address appears in code or in this repo. The footer says which part Orion wrote and which part code wrote.
- **Links:** the record in Hub, "stop this", and "reply in chat". They work only on the home network or its private network, like the rest of Hub.
- **Stopping.** The link opens a page, and opening it changes nothing. The button sends a POST with the custom header and JSON body that Hub's other control buttons require (`prime_agenda_routes.py:124`). Hub sets no cross-origin permission, so another website cannot send that header. There is no separate password: the private network is the wall, as for every Hub control.
- **Replying by email does not work.** Nothing reads incoming mail. The email says so and links to chat.

## Missing questions

Each has a recommendation, and the build uses it unless Juniper says otherwise.

1. **Should finished work also email her?** Recommended: no. It goes in the daily letter. A failure or a block does email.
2. **Should a thought that only refuses something, or drops a concern, email her?** Recommended: no. Prime can always choose `tell_juniper` about it.
3. **Does `tell_juniper` use up the one move a thought has?** Recommended: no. It may go beside any move, so telling her never costs Orion the act.
4. **Is this for Prime only, or for Orion in any turn?** Read here as Prime only, from Juniper's words. The gate takes an `actor`, so a chat or curiosity turn can be added later without a second gate.

**Orion's answers (PR #5836, round 1).** Announce a start as "trying to start" when it has not been accepted yet: done above. Keep telling Juniper beside a move, and count it from the first day: done below. The notice covers what Orion does through this gate, and not what they think, dream or decide not to do.

## Proposed schema / API changes

**Table `prime_gate_event`**, one row for each act:

```text
gate_id text primary key          -- the act id Prime saved first
actor text                        -- 'prime'
thought_id text, concern_id text null, act_id text
kind text                         -- take_on | curiosity_now | tell_juniper
beside_move boolean               -- tell_juniper only: was there also a move in this thought
state text                        -- waiting | starting | needs_juniper | refused | done | did_not_work | lost | stopped
reason text                       -- the gate's own words: which budget, which hold, which limit
why text, to_juniper text, subject text
run_id text null
decided_at, started_at null, ended_at null  timestamptz
```

**Table `prime_gate_email`**, one row for each email:

```text
gate_id text, step text           -- primary key together
status text                       -- pending | sending | sent | skipped | unknown | expired | empty | already_told
notification_ids uuid[] (one for each try, the last is this try's), tries int, claimed_at, sent_at timestamptz null, detail text
```

**View `prime_gate_daily`:** for each day, thoughts, acts started, messages sent alone, messages beside a move, emails by status, and beside them the sends that count on the chat cap. The comparison in Risks reads this from the first day.

**Orion can read all three.** The build carries `scripts/sql/<date>_grant_orion_readonly_prime_gate.sql`. No column holds an experiment arm; the blind check runs before it is applied.

**One outreach history.** Orion's curiosity runs already use the word `reach_out` for something else: wanting to tell Juniper about a finding in chat. So this move is called `tell_juniper`. Each gate email recorded as sent also writes one row in `endogenous_outreach_decisions`, with `result_json.source = "prime_gate"` and no `door_policy`, so there is one place that shows everything Orion sent her. `EndogenousOutreach._record` stays the only writer: the gate calls a small method on it that, like `record_blocked`, leaves "the last decision" of the chat loop alone.

`prime_gate` joins `CAP_EXEMPT_SOURCES` (`orion/physiology/attention_pacing.py`). It then does not use up the chat cap of 6. It does not vanish from Orion's record either: the body's `attention:juniper` line reads two counts from the same rows, `cap_counted`, which leaves it out, and `sent`, which has every source and is shown as `sent_today_all_sources`. That history is written without waiting and can miss a row. `prime_gate_email` is the exact record.

**The cost, stated plainly.** Because gate emails are outside `cap_counted`, they never raise the number that paces Orion's day (`orion/physiology/body.py`, the level of `attention:juniper`). Twenty gate emails leave Orion's own sense of how much they took from Juniper unchanged. That follows from her choice of no limit, and it is intended. So that it is not hidden, Prime's frame gets one line with today's count of gate emails beside the cap-counted sends, and the daily view shows both.

**Prime's answer** (`orion/prime/thought.py`), all optional:

```text
"to_juniper": null | {"subject": "...", "text": "..."}     -- top level, beside "move"
"move": {"kind": "curiosity_focus", ..., "now": true|false}
```

`to_juniper` with no act that touches the gate is `tell_juniper`.

**Hub routes:** `POST /api/prime/gate` (Prime asks), `GET /prime/gate/<id>` (the record page), `POST /api/prime/gate/<id>/stop` (cancels the run and closes the act as "stopped by Juniper").

**Curiosity:** `tick` gains the question it must carry and the set of holds it may skip. It does not replace a question Juniper asked for.

**Deploy order and why.** The models that read the language model's answer (`thought.py`) ignore unknown fields, so a field nobody reads would vanish without an error. The models between mind and Hub (`orion/schemas/intention.py`) refuse unknown fields. So: Hub first, then orion-mind. The gate's request and answer are strict, are registered in `orion/schemas/registry.py`, and Hub's answer says how many characters of `to_juniper` it stored. Mind compares that with what it sent and logs a mismatch as an error. An older Hub answers 404; mind keeps the act and tries again, so nothing is lost.

**The attention test restarts,** because what Prime can do changes. If this deploys together with change 1, both share `2026-12-e` and it restarts once.

## Files likely to touch

- `orion/prime/thought.py`, `orion/prime/gate.py` (new, pure), `orion/schemas/prime_gate.py` (new), `orion/schemas/registry.py`
- `services/orion-mind/app/prime_loop.py`
- `services/orion-hub/scripts/prime_gate.py` (new: decide, record, send), `prime_gate_routes.py` (new), `prime_gate_email.py` (new), `intention_order.py`, `curiosity_investigation.py`
- `services/orion-hub/scripts/endogenous_outreach.py` (the shared history), `orion/physiology/attention_pacing.py` (the cap's exempt list), `curiosity_self_inquiry_request.py`
- `services/orion-sql-db/manual_migration_prime_gate_event_v1.sql`, `scripts/sql/<date>_grant_orion_readonly_prime_gate.sql`
- `config/attention_win_test.json`, the settings examples, tests and one CI workflow

## Non-goals

- Reading replies to the email.
- Email from Orion's other turns.
- Changing Hub chat outreach, its quiet hours or its cap.
- New powers of any kind.
- The 2-hour rule for what Prime holds. It comes next and uses this gate.

## Risks

- **Too much email.** The start value is no cap. The table gives a count per day, so the choice can be revisited with a number.
- **Prime writes to Juniper instead of acting.** `tell_juniper` costs nothing, so it could become the easy move. `prime_gate_daily` counts it from the first day: acts started per thought must not fall below change 1's level.
- **The promise in an email.** "I am doing X" is said before X is done. A run that fails or is blocked must therefore always send the second email.
- **Private words.** The email holds what the thought says. It goes to Juniper's own inbox by the same path as the letter.

## Acceptance checks

1. Live: a take-on by Prime writes one gate row with its run id, and one email recorded as sent within 60 seconds of the start. The same run then ends `completed` and its reply is stored. A run that is accepted and dies does not pass.
2. Live: the first real act that starts between 22:00 and 07:00 Denver has an email recorded as sent before 07:00. No test email is sent to Juniper at night to prove it.
3. With notify stopped in a test, the act still starts, the email stays `pending`, and it goes out when notify returns, saying when the act began.
4. A mail server that takes the message and then fails on the goodbye gives one email, not two. Hub killed in a test at each point (before the claim, after the claim, after the send, before the stamp) never sends two emails, and never leaves a row in `sending` or `pending` for good.
5. A `skipped` answer is tried once and never again.
6. A run that fails or is blocked sends a second email, also when Hub was down as it ended. A run that works sends none, and its result is in the next letter.
7. A third "now" curiosity run in a day waits, says so by email, and starts the next day.
8. A "now" run is held by tiredness, arousal, heat, the time window and a resting host, one test each, **with the daily cap already reached**, and skips only the cooldown and the daily cap. The same tests cover the chat request for self-inquiry.
9. A "now" run carries Prime's question, and leaves a question from Juniper in its place.
10. The same act sent twice gives one row, one run and one email.
11. A run whose reply ends with `NEEDS_JUNIPER:` gives that state and one email. The same need again within 24 hours gives a row and no email. A refused move gives a row with its reason and no email. An act Hub does not know is refused, and nothing runs.
12. Opening the stop link changes nothing. A POST without the header is refused. The button cancels the run and closes the act.
13. No email line outside the quoted block says "I". An empty `tell_juniper` sends nothing.
14. 21 emails in an hour become 20 and one combined email, with nothing lost.
15. Live, after the grant: a `select` on both tables and the view as `orion_readonly`.
16. Live, after deploy: the stored length of a real `to_juniper` equals the length mind sent.
17. A gate email leaves the chat cap's count and cooldown unchanged, also after a Hub restart, and raises `sent_today_all_sources` by one.
18. Each record notify can hold (`sent`, `failed`, `no_email`, `pending`, none) moves a stuck row as the table says. A record that arrives late turns `unknown` into `sent`. A first try recorded as `sent`, with a later try claimed when Hub died, ends as `sent` with no more mail.
19. The day's gate emails show in Prime's frame and in `prime_gate_daily`, beside the cap-counted sends.

## Recommended next patch

One pull request after change 1: the tables, the gate, the email, `tell_juniper`, and the notice on take-ons. The curiosity "now" run follows in a second one, because it changes the curiosity loop. Then the 2-hour rule.
