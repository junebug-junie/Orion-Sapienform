# Reverie questions that miss the daily focus cap wait, and minting pauses at 3

Status: BUILT (not deployed; deploy not before 2027-01-09 04:21Z).
Date: 2026-12-25. Numbers refreshed 2026-12-26.
Builds on: `docs/superpowers/specs/2026-11-18-reverie-questions-design.md` (Patches 1–3).
Related: PR #5960 merged 2026-12-26 (rehearse uses Juniper's last turn only). This design sits on that main.

Juniper, 2026-12-25: pick the path that will not make a backup, then write the design.

## Arsonist summary

A reverie question that hits the daily curiosity cap is kept and never offered again. In the last 7 days that happened 19 times. The wait list that already exists is for a full focus slot only. Cap hits skip it, so the pause that stops new questions never fires.

The fix is small. A cap hit waits, the same way a full slot already waits. The existing pause stays at 3 waiting questions. New focus-bound reveries stop until curiosity catches up. The wait list cannot grow without bound.

Do not raise the daily cap. Do not dump the 36 old cap hits from the last 14 days onto the wait list. Last 7 days sent 15 questions to curiosity, about 2 a day, so adopting those 36 would occupy the slot for well over a week.

## Current architecture

Live numbers, read 2026-12-26 with `scripts/orion_sql_read.py`.

- Reverie may write at most 8 questions a day (`ORION_REVERIE_MAX_PER_DAY`, default 8).
- Curiosity accepts at most 3 reverie questions a day (`ORION_REVERIE_FOCUS_MAX_PER_DAY`, default 3). Hub enforces the same key a second time in `services/orion-hub/scripts/curiosity_focus_listener.py`.
- Focus-bound kinds now include `dice` and `agenda_thread` as well as absence, lost bet, far memory, and rehearse (`FOCUS_SEED_KINDS` in `orion/schemas/reverie.py`).
- Last 7 days: 47 `reverie_question` rows, 43 of them focus-bound kinds, 15 sent to the focus slot, 19 stopped by `focus cap reached`. None of those 19 later reached curiosity.
- Waiting now: 2, both slot-full waits (`rehearse` at 2026-12-26 06:38Z, `lost_bet` at 08:04Z). Cap hits are still not marked `waiting`.
- Last 14 days: 36 accepted cap hits still inside the 14-day lapse window.

What the code does today:

1. A focus-bound question is accepted. `_run` in `services/orion-thought/app/reverie.py` counts routes in the last 24 h. `run_reverie_once` only calls `_run`.
2. If the count is already 3, it stores `routed_to = none`, note `focus cap reached (3 of 3 in 24 h)`, and leaves `offer_status` empty. An unreadable 24 h count is treated as cap reached, so the cap still holds. It also stores that same note, although no count was read. That note is false. Tests lock "no wait": `test_a_question_refused_for_the_cap_does_not_wait` in `test_reverie_threads.py` (threads on) and `test_the_focus_cap_keeps_the_question_but_does_not_route_it` in `test_reverie_questions.py` (threads off by default; that Fake also drops `offer_status`).
3. Patch 3 waiting is only for a full slot. `is_slot_full_refusal` in `services/orion-thought/app/reverie_threads.py` says the cap is not "early", so the question does not wait.
4. If Hub itself refuses for the cap, a waiting re-offer already stays waiting and retries after 900 s. The mint path does not.
5. When 3 accepted focus-bound questions are `offer_status = waiting`, new focus-bound seeds pause. No model call. Pool kinds (`body_change`, `contradiction`) still mint. `ORION_REVERIE_WAITING_BACKLOG_MAX` default 3. The pause does not check whether threads are on (`focus_paused` in `_run`).
6. Dice has three gates already. It is not dealt when the 24 h focus cap has no room (`_dice_turn`), not dealt while 3 questions wait (`dice = not focus_paused and ...` in `_run`), and not dealt while a dice question itself waits or for 24 h after a hand was dealt or sent (`dice_due`). Also, a poll that re-offers a waiting question ends there, before dice is considered. Other focus kinds still mint until 3 questions wait.
7. A waiting question older than 14 days lapses. The lapse note says it waited for the focus slot. Re-offer sends the oldest waiting question when the slot is free and the 24 h cap has room. No model call.
8. Hub's reverie tab and the day letter already say "waiting for the focus slot" when `offer_status` is `waiting`. Lapse words say "waited for the focus slot, lapsed". A cap hit today reads as "kept, not sent".
9. The loop is `run_reverie_worker`. It runs one poll, then sleeps `ORION_REVERIE_INTERVAL_SEC` (60 s; the live `.env` says 60). Polls never overlap. A poll that asks the model can take up to `STANCE_REACT_TIMEOUT_SEC` (360 s).

The integration seam is already in place. Reverie emits `reverie_question`. This change adds no new experience kind, channel, or organ.

Cortex: no new model call. Waiting and re-offer are the existing poll path. A later dig is curiosity's own investigate run, already a traced verb.

## Missing questions

None remaining. Juniper asked for the path that will not back up. That path is wait plus the existing pause of 3, with no dump of old cap hits.

## Proposed schema / API changes

No new table, column, channel, or env key.

Reuse:

- `reverie_question.offer_status = waiting`
- `ORION_REVERIE_FOCUS_MAX_PER_DAY` (stays 3)
- `ORION_REVERIE_WAITING_BACKLOG_MAX` (stays 3)
- `ORION_REVERIE_THREAD_LAPSE_DAYS` (stays 14)

Behavior change, mint path, only when threads are on and the seed is focus-bound:

- Cap reached: store `offer_status = waiting`, route note `waiting to be offered again: the daily cap is reached`.
- Hub refuses a fresh mint for the cap: same wait. Today that refusal does not wait. The exact words are in "The cap refusal contract" below.
- Unreadable 24 h count: still does not route, and does not wait. The count is unknown, so the question is not treated as a known cap hit. It gets its own note: `focus count unreadable, not routed`. This holds with threads on or off. `focus cap reached (N of M in 24 h)` is written only when a count was read (threads off). `offer_status` stays empty, so nothing re-offers the row and the pause does not count it. The day letter shows "kept, not sent", and Hub's reverie tab shows the note itself.
- Routing off (`ORION_REVERIE_FOCUS_MAX_PER_DAY=0`): still does not wait. That is a switch, not a delay.
- Threads off: keep today's "kept, not sent". Waiting needs the re-offer poll.
- Dice: no change of its own. With threads on, its gates all stay. With threads off, the pause no longer blocks dice either. But cap waits would crowd the dice out, so the build goes live after the dice trial ends. See "The dice trial" below.

Re-offer path: already keeps waiting when Hub refuses for the cap. Leave that.

Sweep on start: do **not** adopt old `focus cap reached` rows. Those 36 stay as they are. Only new cap hits wait. No new rule is needed: `sweep_waiting_reverie_questions` in `services/orion-thought/app/store.py` adopts only rows whose note starts with one of Hub's two slot-full messages. Keep the cap words out of that list.

Pause: still 3, and cap waits fill it, because `waiting_count` already counts every accepted focus-bound `waiting` row. One change: the pause applies only when threads are on. With threads off nothing re-offers or lapses a waiting row, so 3 leftover rows would pause focus-bound questions for good.

Lapse: a wait older than 14 days still becomes `lapsed`. The lapse note and display words must not claim the slot was the reason. Use `lapsed: waited 14 days to be offered again` and `waited to be offered again, lapsed`.

Order: unchanged, oldest first. See "Why oldest first" below. The focus row's `why` (`focus_why` in `services/orion-thought/app/reverie.py`) also says when the question was asked, `asked <created_at> UTC`, before the refs so the 500-character cap cannot cut it. Today the run that digs a waited question cannot see that it waited. The text comes only from `created_at`, so a fresh offer and every re-offer send the same words. That matters: Hub makes the focus id from the question and the `why`, so words that changed between tries could queue one question twice after a lost reply. The deploy itself changes the words once: a question whose reply was lost just before it could be dug twice. That is a one-time, small risk.

Display: Hub tab and day letter already key off `offer_status = waiting`. After this change a cap wait must not read as "kept, not sent". Today's waiting and lapse words say the focus slot, which is true for a full slot and misleading for a cap. `routed_words` in `orion/reverie/questions.py` gets waiting and lapse phrases that cover both: waiting to be offered again, and waited to be offered again, lapsed. Hub's tab fallback in `services/orion-hub/static/js/reverie-tab.js` and the test that asserts the old waiting phrase change with those words. The route note still names the real reason.

### The cap refusal contract

Two different checks can stop a question at the cap. Only the second one reads another service's words.

| Where | Today's words | How the build decides to wait |
|---|---|---|
| Thought's own count, in `_run` | `focus cap reached (N of M in 24 h)` | By the branch itself. No text is matched. |
| Hub's count, in `services/orion-hub/scripts/curiosity_focus_listener.py` | `the reverie focus cap is reached (N of M in 24 h)` | `is_cap_refusal`, by prefix |

- New constant `REVERIE_CAP_REFUSED = "the reverie focus cap is reached"` in `orion/curiosity/focus.py`, beside `PENDING_KEPT` and `JUNIPER_PROTECTED`. Both services import that file.
- Hub builds its refusal from the constant. The words it sends do not change, so the two services can deploy in either order.
- New `is_cap_refusal` in `services/orion-thought/app/reverie_threads.py`: true only when the note starts with `FOCUS_REFUSED_PREFIX` (`focus refused: `, already in that file) followed by `REVERIE_CAP_REFUSED`. `is_slot_full_refusal` stays slot-only. Hub's "switched off" refusal (cap 0) matches neither.
- Hub test: `test_the_reverie_daily_cap_holds` in `services/orion-hub/tests/test_curiosity_focus.py` drives a real refusal and asserts that it starts with the constant.
- Thought test: `is_cap_refusal` is true for the full literal `focus refused: the reverie focus cap is reached (3 of 3 in 24 h)`, and false for both slot-full messages, the switched-off message, and no answer. The literal is typed out, so a change to the constant fails this test.

No stored `reverie_question` note holds a Hub cap refusal on 2026-12-26. A later re-offer overwrites a note, so this does not prove that none ever happened.

### How long a wait can take

Once the slot is free and the 24 h cap has room:

- Normally: the next poll, so about 60 s. If a model call is running, up to about 360 s more.
- After Hub refused that same question: up to 900 s (`REOFFER_RETRY_SEC`) plus one poll. Other waiting questions do not share that delay. Thought's own cap or slot check does not start it. A restart clears it.
- The offer itself times out after 10 s and counts as a try.

The poll is not the real wait. The slot and the cap are. The hard end is the 14-day lapse.

Past waits, read 2026-12-26: 47 questions were turned away for a full slot and later reached curiosity. From written to sent (`routed_at - created_at`), the median was 18.0 h and the longest 81.9 h. These are finished waits. Such a row is now `offer_status = sent`, so it is not in a count of `waiting` rows. No row in the table is `lapsed` or `dropped`, and 2 still wait. No cap hit has ever waited, so this does not measure how long a cap wait will take.

```sql
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY h) AS median_h, max(h) AS max_h, count(*)
FROM (SELECT extract(epoch FROM routed_at - created_at) / 3600 AS h
      FROM reverie_question WHERE route_note LIKE '%re-offered%') x
```

### Why oldest first

- The list is short. It holds about 3 questions, and the cap lets up to 3 through a day. When it is full, a new question waits about 1 day at 3 a day, or 1.5 days at the 2 a day of the last week.
- It will often be full. The last 7 days made about 5 accepted focus-bound questions a day (37 in all), and at most 3 can go.
- Newest first would leave the oldest ones stuck until day 14. They would keep holding places in the pause of 3, and block new questions while they sit there.
- Waited questions still get dug. In the last 30 days, 31 waited questions were explored and 1 was set aside. This shows no large harm from waiting. It does not measure drift.
- The cost is real: with a full list, a question asked today goes behind up to 3 older ones.

The answer to drift is to let the dig see the question's age, and set it aside if the moment has passed. A run can already set a focus aside.

### The dice trial

Juniper's dice design gives the dice 1 of the 3 daily turns for 14 days (`docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md`, "Who gets the 3 turns"). Losing that turn is not intended, and this build would often take it:

| Dice due, 2 of 3 sent today | What the poll does |
|---|---|
| Nothing waiting, slot free | deals the dice |
| 1 waiting, slot free | sends the waiting question; no dice |
| 1 waiting, slot full | deals the dice; if that leaves a question, it waits, and no new hand is dealt until 24 h after it is sent |
| 3 waiting, slot full | neither |

These rows come from a run of today's code with test fakes. Today only slot-full waits do this. After the build, cap hits wait too, and about 5 accepted questions a day compete for 3 places. So the list would rarely be empty, and the dice would often lose their turn. How often is not measured.

The trial needs its daily hand to be judged at all. So:

- **The build goes live after the trial.** The first hand was dealt 2026-12-26 04:21Z, so the last can be dealt before 2027-01-09 04:21Z (`CANARY_DAYS`). Writing and reviewing the build can happen before that. The cost of holding it is that cap hits keep being lost until then, as today.
- **If Juniper keeps the dice after the trial, or wants this live sooner,** the dice need a kept place first: one of the 3 daily places held for a due hand, and the hand exempt from the pause. That is not in this patch.

## Proposal mode

**What capability changes.** A reverie question that misses the daily focus cap stays eligible for curiosity. New focus-bound questions pause once 3 are waiting.

**What data is touched.** Existing `reverie_question` rows: `offer_status`, `route_note`, later `routed_to` / `routed_at` / `outcome` when a re-offer lands. No new store.

**Privacy boundary.** None. Same rows Juniper and Orion already read.

**What trace proves it worked.** After deploy: one live cap hit has `offer_status = waiting`. `waiting` count stays at most 3, or at most 3 plus any slot-full waits already in flight on that poll. A later day, that same `question_id` has `routed_to` like `focus:%` or `offer_status = lapsed`. The organ roundup still shows reverie questions. Curiosity still gets at most 3 reverie focuses in 24 h.

**Dangerous failure mode.** Adopting the old 36 would fill curiosity for well over a week and starve new questions. Raising the cap would spend more investigate runs. A wait with the pause off would grow by the day's cap hits: 7 on 2026-12-19, 6 on 2026-12-21. This design adopts none of the old rows, leaves the cap at 3, and keeps the pause at 3.

**How to disable or roll back.** Set `ORION_REVERIE_THREADS_ENABLED=false` to return to Patch 1 routing, including cap hits that do not wait. Or revert the patch. Rows already waiting can be left. With threads off, re-offer and the 14-day lapse both stop, so they stay `waiting`, and the pause ignores them. When threads come back on, the first poll that can read them lapses every row older than 14 days. That happens before the pause is counted. Younger rows are offered again as normal. Nothing has to clear them by hand. A revert of the whole patch also removes the pause fix: leftover rows then count in the pause again, and with threads on they drain by re-offer or lapse.

## Files likely to touch

- `docs/superpowers/specs/2026-12-25-reverie-focus-cap-wait-design.md` (this)
- `docs/superpowers/specs/2026-11-18-reverie-questions-design.md` (one status line: cap hits now wait)
- `services/orion-thought/app/reverie.py` (cap branch in `_run`; Hub cap refusal on mint; unreadable-count note; pause only with threads on; asked time in `focus_why`; lapse note)
- `services/orion-thought/app/reverie_threads.py` (waiting note for a cap; new `is_cap_refusal`; `is_slot_full_refusal` stays slot-only)
- `orion/curiosity/focus.py` (new constant `REVERIE_CAP_REFUSED`)
- `services/orion-hub/scripts/curiosity_focus_listener.py` (build the same refusal words from the constant)
- `services/orion-hub/tests/test_curiosity_focus.py` (pin the refusal to the constant)
- `services/orion-thought/tests/test_reverie_questions.py` (keep the threads-off "does not route" case; add a threads-on wait case; Fake must keep `offer_status`; `test_waiting_backlog_pauses_focus_mint_with_no_model_call` and `test_waiting_backlog_still_mints_pool_kinds` must turn threads on, or the second one passes with no pause active; `test_focus_why_names_the_seed_and_refs` gains the asked time)
- `services/orion-thought/tests/test_reverie_threads.py` (flip the threads-on cap test to wait; three assertions hold the old lapse and waiting words and change with them; its Fake must return a `waiting_count` taken from its waiting rows, lower once a row lapses)
- `services/orion-thought/tests/test_reverie_store_pg.py` (the sweep picks rows in SQL, so only a Postgres test can prove it)
- `services/orion-thought/README.md`
- `orion/reverie/questions.py` (waiting and lapse words that do not claim the slot is full)
- `services/orion-hub/static/js/reverie-tab.js` and `services/orion-hub/tests/test_reverie_routes.py`

No env key change. The comments that say only a full slot waits change in `services/orion-thought/.env_example`, `settings.py` and `reverie.py`. No migration. No change to what Hub does: it still refuses a 4th reverie focus in 24 h.

## Non-goals

- Raising `ORION_REVERIE_FOCUS_MAX_PER_DAY`
- Raising or removing `ORION_REVERIE_WAITING_BACKLOG_MAX`
- Adopting the 36 old cap hits
- A new jam organ, painting picker, or auto-start after the daily roundup
- Repair of `too_long` refusals or contradiction mint failures
- Changing curiosity's one-slot rule
- Changing the 8-a-day mint cap, except as the pause already does when 3 wait

## Acceptance checks

1. Unit: with threads on, a focus-bound mint with 3 routes in 24 h stores `offer_status = waiting` and does not call Hub. Flip `test_a_question_refused_for_the_cap_does_not_wait`.
2. Unit: with threads off, the cap still keeps the question and does not route it. Keep `test_the_focus_cap_keeps_the_question_but_does_not_route_it`. If that Fake starts recording `offer_status`, it stays empty.
3. Unit: Hub cap refusal on a fresh mint also waits, with threads on.
4. Unit: routing off still does not wait.
5. Unit: an unreadable 24 h count does not route, does not wait, and stores `focus count unreadable, not routed`.
6. Unit: with 3 waiting, a new focus-bound mint pauses and makes no model call. Pool kinds still mint. The existing backlog tests stay green once their Fake has threads on.
7. Unit: re-offer still refuses while the 24 h cap is full, then sends the oldest waiter when the cap has room.
8. Unit: a cap wait older than 14 days lapses, and the lapse words do not say the slot.
9. Postgres test: the start-up sweep leaves a `focus cap reached` row and a `focus count unreadable` row alone, and adopts a slot-full row (the control).
10. Unit: the two contract tests above, one in Hub and one in thought.
11. Unit: with threads off and 3 rows `waiting`, a focus-bound question still mints.
12. Unit: threads back on with 3 rows older than 14 days: the first poll lapses all 3 and still mints. The Fake's `waiting_count` must fall as rows lapse, or this check proves nothing about the order.
13. Unit: `focus_why` gives the same words on a fresh offer and on a re-offer.
14. Live, after deploy, `UNVERIFIED` until then: the next cap hit is `waiting`. `SELECT count(*) FROM reverie_question WHERE offer_status = 'waiting'` stays small. A later re-offer of that id either reaches `focus:` or lapses. Hub still refuses a 4th reverie focus in 24 h.

## Recommended next patch

One patch, after Juniper's yes to build:

1. Cap hit and Hub cap refusal on mint set `waiting`, with threads on.
2. Flip the threads-on cap test. Keep the threads-off "does not route" test.
3. The cap refusal constant and its two tests, the unreadable-count note, the pause only with threads on, and the asked time in the focus `why`.
4. Add the pause, re-offer, lapse, unreadable-count, and no-adopt checks.
5. Waiting and lapse display words, Hub tab, README, and the parent spec status line.

Stop after that patch. Do not raise the cap in the same change.

Deploy not before 2027-01-09 04:21Z ("The dice trial"). Deploy needs Juniper's yes, and names `orion-thought` and `orion-hub`: the display words and the refusal constant are in both. No schema migrate.
