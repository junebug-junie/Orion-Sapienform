# Reverie questions that miss the daily focus cap wait, and minting pauses at 3

Status: DESIGN. Proposal mode. Nothing here is built.
Date: 2026-12-25. Numbers refreshed 2026-12-26.
Builds on: `docs/superpowers/specs/2026-11-18-reverie-questions-design.md` (Patches 1–3).
Related: PR #5960 merged 2026-12-26 (rehearse uses Juniper's last turn only). This design sits on that main.

Juniper, 2026-12-25: pick the path that will not make a backup, then write the design.

## Arsonist summary

A reverie question that hits the daily curiosity cap is kept and never offered again. In the last 7 days that happened 19 times. The wait list that already exists is for a full focus slot only. Cap hits skip it, so the pause that stops new questions never fires.

The fix is small. A cap hit waits, the same way a full slot already waits. The existing pause stays at 3 waiting questions. New focus-bound reveries stop until curiosity catches up. The wait list cannot grow without bound.

Do not raise the daily cap. Do not dump the 36 old cap hits from the last 14 days onto the wait list. That dump would be a 12-day pile at 3 digs a day.

## Current architecture

Live numbers, read 2026-12-26 with `scripts/orion_sql_read.py`.

- Reverie may write at most 8 questions a day (`ORION_REVERIE_MAX_PER_DAY`, default 8).
- Curiosity accepts at most 3 reverie questions a day (`ORION_REVERIE_FOCUS_MAX_PER_DAY`, default 3). Hub enforces the same key a second time in `services/orion-hub/scripts/curiosity_focus_listener.py`.
- Focus-bound kinds now include `dice` and `agenda_thread` as well as absence, lost bet, far memory, and rehearse (`FOCUS_SEED_KINDS` in `orion/schemas/reverie.py`).
- Last 7 days: 47 `reverie_question` rows, 43 of them focus-bound kinds, 15 sent to the focus slot, 19 stopped by `focus cap reached`. None of those 19 later reached curiosity.
- Waiting now: 2, both slot-full waits (`rehearse` at 2026-12-26 06:38Z, `lost_bet` at 08:04Z). Cap hits are still not marked `waiting`.
- Last 14 days: 36 accepted cap hits still inside the 14-day lapse window.

What the code does today:

1. A focus-bound question is accepted. `run_reverie_once` in `services/orion-thought/app/reverie.py` counts routes in the last 24 h.
2. If the count is already 3, it stores `routed_to = none`, note `focus cap reached (3 of 3 in 24 h)`, and leaves `offer_status` empty. Tests lock this: `test_the_focus_cap_keeps_the_question_but_does_not_route_it` and `test_a_question_refused_for_the_cap_does_not_wait`.
3. Patch 3 waiting is only for a full slot. `is_slot_full_refusal` in `services/orion-thought/app/reverie_threads.py` says the cap is not "early", so the question does not wait.
4. If Hub itself refuses for the cap, a waiting re-offer already stays waiting and retries after 900 s. The mint path does not.
5. When 3 accepted focus-bound questions are `offer_status = waiting`, new focus-bound seeds pause. No model call. Pool kinds (`body_change`, `contradiction`) still mint. `ORION_REVERIE_WAITING_BACKLOG_MAX` default 3.
6. A waiting question older than 14 days lapses. Re-offer sends the oldest waiting question when the slot is free and the 24 h cap has room. No model call.
7. Hub's reverie tab and the day letter already say "waiting for the focus slot" when `offer_status` is `waiting`. A cap hit today reads as "kept, not sent".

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

- Cap reached: store `offer_status = waiting`, route note `waiting for the focus slot: the daily cap is reached; offered again when the cap has room`.
- Hub refuses a fresh mint for the cap: same wait. Today that refusal does not wait.
- Routing off (`ORION_REVERIE_FOCUS_MAX_PER_DAY=0`): still does not wait. That is a switch, not a delay.
- Threads off: keep today's "kept, not sent". Waiting needs the re-offer poll.

Re-offer path: already keeps waiting when Hub refuses for the cap. Leave that.

Sweep on start: do **not** adopt old `focus cap reached` rows. Those 36 stay as they are. Only new cap hits wait.

Pause: unchanged. `waiting_count` already counts every accepted focus-bound `waiting` row, so cap waits fill the same pause of 3.

Lapse: unchanged. A cap wait older than 14 days becomes `lapsed`.

Display: Hub tab and day letter already key off `offer_status = waiting`. After this change a cap wait must not read as "kept, not sent". Today's waiting words say "waiting for the focus slot", which is true for a full slot and misleading for a cap. `routed_words` in `orion/reverie/questions.py` gets one waiting phrase that covers both: the question is waiting to be offered again. The route note still names the real reason.

## Proposal mode

**What capability changes.** A reverie question that misses the daily focus cap stays eligible for curiosity. New focus-bound questions pause once 3 are waiting.

**What data is touched.** Existing `reverie_question` rows: `offer_status`, `route_note`, later `routed_to` / `routed_at` / `outcome` when a re-offer lands. No new store.

**Privacy boundary.** None. Same rows Juniper and Orion already read.

**What trace proves it worked.** After deploy: one live cap hit has `offer_status = waiting`. `waiting` count stays at most 3, or at most 3 plus any slot-full waits already in flight on that poll. A later day, that same `question_id` has `routed_to` like `focus:%` or `offer_status = lapsed`. The organ roundup still shows reverie questions. Curiosity still gets at most 3 reverie focuses in 24 h.

**Dangerous failure mode.** Adopting the old 36 would fill curiosity for about 12 days and starve new questions. Raising the cap would spend more investigate runs. A wait with the pause off would grow by about 5 questions a day. This design adopts none of the old rows, leaves the cap at 3, and keeps the pause at 3.

**How to disable or roll back.** Set `ORION_REVERIE_THREADS_ENABLED=false` to return to Patch 1 routing, including cap hits that do not wait. Or revert the patch. Rows already waiting can be left; re-offer is harmless if threads stay on, and idle if threads are off.

## Files likely to touch

- `docs/superpowers/specs/2026-12-25-reverie-focus-cap-wait-design.md` (this)
- `docs/superpowers/specs/2026-11-18-reverie-questions-design.md` (one status line: cap hits now wait)
- `services/orion-thought/app/reverie.py` (cap branch; Hub cap refusal on mint)
- `services/orion-thought/app/reverie_threads.py` (waiting note for a cap; `is_slot_full_refusal` stays slot-only)
- `services/orion-thought/tests/test_reverie_questions.py`
- `services/orion-thought/tests/test_reverie_threads.py`
- `services/orion-thought/README.md`
- `orion/reverie/questions.py` (waiting words that do not claim the slot is full)
- Hub reverie tab tests if they assert the old waiting phrase

No `.env_example` change. No migration. No Hub listener change: Hub still refuses a 4th reverie focus in 24 h.

## Non-goals

- Raising `ORION_REVERIE_FOCUS_MAX_PER_DAY`
- Raising or removing `ORION_REVERIE_WAITING_BACKLOG_MAX`
- Adopting the 36 old cap hits
- A new jam organ, painting picker, or auto-start after the daily roundup
- Repair of `too_long` refusals or contradiction mint failures
- Changing curiosity's one-slot rule
- Changing the 8-a-day mint cap, except as the pause already does when 3 wait

## Acceptance checks

1. Unit: a focus-bound mint with 3 routes in 24 h stores `offer_status = waiting` and does not call Hub. Replaces the two tests that currently require no wait.
2. Unit: Hub cap refusal on a fresh mint also waits.
3. Unit: routing off still does not wait.
4. Unit: with 3 waiting, a new focus-bound mint pauses and makes no model call. Pool kinds still mint. Existing backlog tests stay green.
5. Unit: re-offer still refuses while the 24 h cap is full, then sends the oldest waiter when the cap has room.
6. Unit: a cap wait older than 14 days lapses.
7. Unit: start-up sweep does not adopt old `focus cap reached` rows.
8. Live, after deploy, `UNVERIFIED` until then: the next cap hit is `waiting`. `SELECT count(*) FROM reverie_question WHERE offer_status = 'waiting'` stays small. A later re-offer of that id either reaches `focus:` or lapses. Hub still refuses a 4th reverie focus in 24 h.

## Recommended next patch

One patch, after Juniper's yes to build:

1. Cap hit and Hub cap refusal on mint set `waiting`.
2. Flip the two tests that currently forbid that wait.
3. Add the pause, re-offer, lapse, and no-adopt checks.
4. README and the parent spec status line.

Stop after that patch. Do not raise the cap in the same change.

Deploy needs Juniper's yes, and names `orion-thought` (and Hub only if a display string changes). No schema migrate.
