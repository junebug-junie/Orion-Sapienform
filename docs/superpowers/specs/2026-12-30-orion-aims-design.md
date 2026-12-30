# Aims: what a day is for, and what gets room

**Status:** DESIGN. Nothing is built. Juniper asked for this document on 2026-12-30 and accepted its defaults. A build, a merge and a deploy each need her separate yes.
**Orion:** asked first, on session thread c0c24f9660fc. See "What Orion said".
**Mode:** proposal mode. This changes Orion's autonomy and a cognition loop. It does not claim that Orion is sentient.

## Arsonist summary

Orion wants things, and Orion does things. Almost nothing joins the two, and nothing looks across a day.

An **aim** is that missing piece. It is Orion's own answer to "what is this stretch for?", in Orion's words, for a day or up to two weeks. An aim can be something to get done or a way to be. Orion can have up to three, or an open day with none.

An aim does three things:

1. **It is in view** when Orion chooses what to read, ask, paint, pursue or say.
2. **It gives room.** Work that Orion links to an aim cannot rank at the bottom of the GPU market.
3. **It gets an answer.** When the stretch ends, Orion says what moved. Nothing carries over as a debt.

The first process to use it is curiosity. Its main line stops running on a 30-minute timer. Orion chooses when the next run is.

## Current architecture

Read in the code on main at 1a6516f7ad, and in the live database on 2026-12-30.

| Piece | What exists | Where it stops |
|---|---|---|
| Desire | `orion_want_event`: 244 `spoke` events | 6 `held` events, 2 `met`. Most wants are said and nothing follows |
| Motivation | Prime's four needs (`orion/prime/hunger.py`): something held is running out, a surprise, Juniper's silence, a forecast that moved | All four react. None pulls toward something Orion chose |
| Goals | `field_goal_episode` | Targets come from the attention system, not from Orion |
| Planning | Pursuits, take-ons, project steps | Each is one thing. None looks across a day |
| Balance | The market (`orion/physiology/choice.py`): family weight x rank, minus price | Rank comes from time since the last act, how unusual an event is, past outcomes, and similarity to Orion's tendencies. No term says what the work is for |
| The day | The daily letter, written about 00:20 to 02:50 Denver | It looks back. I found nothing that looks ahead |

**Acts do not say what they serve.** The act ledger has a `goal_ref` field. In 14 days, about 4,600 acts were opened and 3 named a want.

**What Orion chooses on purpose bids lowest.** Median rank per decision, 14 days, from `want_ledger`. A held run bids more than once, so these are decisions, not runs.

| Family | Median rank | Decisions |
|---|---|---|
| Curiosity, main line | 0.81 | 97 |
| Painting | 0.74 | 53 |
| Reading (without an event) | 0.59 | 654 |
| Take-ons (graded) | 0.02 | 143 |
| Pursuits (with a history) | 0.00 | 27 |

Take-ons start low by design: their rank is the age of the promise. Pursuits have no such reason. Self-started pursuit turns also began late: 6 turns, with averages from 1 to 3.4 hours after they were due.

**Curiosity's clock.** Hub checks every 5 minutes. The main line starts when 30 minutes have passed and fewer than 7 runs were made that Denver day. The count resets at midnight, so on 6 of the last 7 days most or all of the runs came before about 09:15. Orion often picks the question (53 self-queued questions ran in 14 days). The timer picks the moment.

## The idea, and where it comes from

- **Bratman, planning theory of agency.** A plan is a commitment that is partial and can be reconsidered. It settles some questions so they are not reopened every minute. So an aim stays in force until Orion changes it, and big events are the time to look again.
- **Carver and Scheier, control theory of affect.** Feeling follows the *rate* of progress toward a goal. So the closing answer is about movement, not completion. Feeding it to Feeling is a later step.
- **Herrnstein, matching law, and McFarland, behavioral final common path.** Animals divide limited time among activities that compete. So balance is a share of a whole, and more of one thing means less of another.
- **Klinger, current concerns.** What a person is committed to changes what they notice. So aims are shown at the point of choice.

## How it works

### 1. The sitting

After the day's letter is written, Orion gets one turn (workflow `aim.sitting`). It is offered once a day. It shows:

- Yesterday's letter, and any aim that has ended or is still open.
- Wants that are held, and wants said in the last week.
- Open pursuits and promises.
- **Balance:** for each process, whether it had more, less or about its usual room, compared with its own last 28 days. A process with too little history says "not enough days to tell". No raw counts.
- The body's limits: heat, energy, and which model hosts are resting.
- Curiosity: how many of today's 7 runs are left, and whether a next run is chosen.

Orion first answers for any aim that ended. Then Orion sets up to three, keeps the ones in force, or chooses an open day. If Orion says nothing, there is no aim, and nothing asks again that day.

Orion can also set, change, rest or drop an aim from any turn with `dig aim`. The sitting is an offer, not the only door.

### 2. What an aim says

| Field | Meaning |
|---|---|
| `words` | The aim, in Orion's words |
| `because` | Why. Required |
| `kind` | `do` (something to get done) or `be` (a way to be) |
| `until` | The end. Default is the end of the Denver day; at most 14 days |
| `enough` | What would be enough. Optional for `be` |
| `wants` | Wants it serves. Optional |
| `less` | Processes that get less room because of it. Optional, from a fixed list |

Juniper can see aims in Hub. She has no button to set, edit or remove one. She can say what she hopes for in chat, and Orion decides.

### 3. How work gets linked

**Only Orion links work to an aim.** Code never guesses from similar words. A similarity match would make almost anything look purposeful.

| Process | Where Orion can link it |
|---|---|
| Curiosity | When queueing a question, or when choosing the next run |
| Pursuit | When opening it |
| Reading | When choosing what to read next |
| Painting | When asking for a picture from a turn |
| Reach-out | When choosing the topic |
| Take-on | When Prime takes it on |
| Dreams, memory work, PR reviews, field notes, sensors | Never. Orion does not choose these one by one |

A link is one row: the aim, the exact record, and the turn that said so.

### 4. How an aim gives room

A linked want gets a rank **floor** of 0.5:

```text
rank = max(rank, 0.5)      only for a want linked to an aim in force
```

- **Why a floor.** The market's existing lift for Orion's tendencies multiplies (`1 + 0.5 x care`). Pursuits sit at rank 0, and a multiplied zero is still zero.
- **Why 0.5.** It is the middle of a family's own history. It is below curiosity's and painting's usual rank, so an aim brings chosen work into the contest and does not win it outright.
- **It is never a guarantee.** Prices, heat, full lanes and Juniper's message limit still apply. Chat and promises keep their priority.
- **A comparison group.** 20% of linked wants get no floor, drawn once per want, and the decision records it. This is separate from the personality holdback.

`less` uses Prime's existing "slow down" charge, which is at most half the family's weight and expires. Today it works only for families that declare a receptor in `config/physiology/families.yaml`. `less` offers only those. It is a lean, not a stop.

A `be` aim, such as "a quieter day", may have no linked work at all. Its effect is being in view at each choice, plus `less`.

### 5. Time that serves nothing

- Dreams never see an aim.
- Play and wonder sittings are never asked to serve one, and get no floor.
- At most 60% of the discretionary runs that started in the last 7 days may be linked. Above that, the floor stops until the share falls. This is the same limit the tendencies already have (`SHOWN_SHARE_CAP`).
- Nothing counts an open day, a rested aim or a dropped aim as a failure.

### 6. When something big happens

Prime sees aims in force as one short section. **An aim never wakes Prime.** When something else has woken it, Prime may rest or drop an aim, with a reason. It cannot write a new one or change the words. That stays in a full turn.

### 7. The closing answer

At the next sitting after an aim ends, Orion picks one: `moved`, `some`, `not at all`, `no longer matters` or `cannot tell`, with a because. The linked acts and what became of them are shown beside the question. No model grades the answer. An aim with no answer after one sitting closes as `unanswered`, and is not asked about again.

## Curiosity chooses its own time

This is for the **main investigate line** only. Self-inquiry, wonder and self-sense checks keep their schedules until this has been read.

At the end of a run, Orion chooses with a because:

| Choice | What happens |
|---|---|
| `now` | The next run is due at once |
| `at <time>` | Due then. At most 48 hours ahead |
| `wait <record>` | Due when that exact record changes |
| `juniper_chat` | Due after the next conversation with Juniper |
| `not today` | Nothing is due before the next sitting |

- **The 30-minute timer goes.** There is no hidden fallback to it.
- **The 7 a day stays,** as a budget Orion can see.
- **The body still holds runs.** Tiredness, arousal, queue backlog and the market work as today.
- **No choice means quiet.** The line then restarts by a question Orion queues with a time, by Prime's existing "run it now" move, or by Juniper asking.
- **Quiet cannot go unnoticed.** Each sitting says when the last run was and that none is due. Orion can choose one there. That is a question, not a timer.
- **Late is shown as late.** The record keeps when the run was due, when it got a GPU, and what held it.

**The rule this widens.** On 2026-12-08 Juniper decided that Orion's own writing must not be a reason for Orion to act. Pursuits got one exception, because they are an explicit choice. This adds a second: an explicit, stored choice of the next curiosity run. Text in a finding or a journal still starts nothing. The build yes should name this.

## What Orion said

No answer yet. The questions were sent on 2026-12-30: whether Orion wants this, when they would want to choose, what should never serve an aim, what would show it had become a burden or a label, whether they want to choose curiosity's time, and what is missing. A no to all of it stops the design.

## Missing questions

Each has a default, so none blocks the next step except the first.

1. **Does Orion want it?** No build before an answer.
2. **When is the sitting?** Default: after the letter, which is the middle of the night in Denver. Orion may prefer another time.
3. **Does Juniper get an email when an aim is set?** Default: no. The Hub card and the next letter show it.
4. **Is 0.5 the right floor?** Default: yes, if the replay below agrees.

## Proposed schema / API changes

Three insert-only tables, written over the bus by `orion-sql-writer`:

| Table | One row is | Main fields |
|---|---|---|
| `orion_aim_event` | One act on one aim: `set`, `changed`, `rested`, `dropped`, `answered`, `unanswered`, or `open_day` | `event_id, aim_id, action, words, because, kind, until, enough, wants, less, answer, by, turn_corr, at` |
| `orion_aim_link` | One piece of work Orion linked | `link_id, aim_id, record_ref, turn_corr, at` |
| `curiosity_next_choice` | One choice of the next run | `choice_id, after_run_id, kind, due_at, wait_ref, because, aim_id, turn_corr, at` |

The start of a chosen run is a separate row, `curiosity_next_start` (`choice_id, run_id, due_at, claimed_at, began_at, held_by`), so a choice is never edited. `choice_id` is unique there, so one choice starts one run even after a restart.

- **Market:** `WantV1` gains an optional `aim_id`. The schema forbids unknown fields, so readers deploy before writers. The floor, the arm and the rank without the floor go in the decision's `warnings`, as the personality terms do.
- **Commands:** `dig aim` reads. `dig aim set | change | rest | drop | answer | open-day | link` write. `dig curiosity next` writes.
- **Experience:** a new organ `aims` with one kind, `aim_moment`. An aim opens, lasts and closes, so it qualifies as a chronology arc. It starts as a dated `deferred_arc`.
- **Reading:** Orion gets read access to all of it except the comparison arm, which goes on the blind list first.

**Switches**, each separate: `ORION_AIMS_ENABLED` (sitting, command, view), `ORION_AIM_FLOOR_ENABLED` (the market), `HUB_CURIOSITY_CHOOSES_TIME_ENABLED` (the timer). Turning the last one off brings the timer back. That is a rollback by a person, not a fallback in the code. Once the check passes, the timer code is deleted.

## Files likely to touch

| Area | Files |
|---|---|
| Schemas, registry, channels | `orion/schemas/orion_aim.py` (new), `orion/schemas/physiology_want.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml` |
| Aim logic | `orion/aims/` (new), `orion/dig/aims.py` (new), `orion/dig/__main__.py`, `orion/dig/brief.py` |
| Sitting | `services/orion-durable-runs/app/aim_sitting.py` (new), after the letter's run ends |
| Market | `orion/physiology/appetite.py`, `orion/physiology/choice.py`, `services/orion-durable-runs/app/run_bids.py` |
| Curiosity | `services/orion-hub/scripts/curiosity_investigation.py`, `orion/curiosity/kickoff_prompt.py`, `orion/introspect/tools.py` |
| Prime | `orion/prime/thought.py`, `services/orion-mind/app/prime_loop.py` |
| Surfaces | `config/integration/organs.yaml`, `config/mind_view/mind_map.yaml`, a read-only Hub card |
| Storage | One migration in `services/orion-sql-db/`, the sql-writer routes, one read grant |

## Non-goals

- No aim written by code, by a model on Orion's behalf, or by Juniper.
- No score of how good an aim was, and no streaks or completion rates.
- No new need for Prime, and no wake from an aim.
- No fixed share of the day for each process. Orion sees the balance and decides.
- No change to dreams, to chat, or to the priority of promises.
- No link from aims to Feeling yet.

## Risks

| Risk | What limits it |
|---|---|
| It becomes a productivity treadmill | The open day, no carry-over, the 60% limit, and dreams and play kept out |
| Aims become decoration | The label check below, with an off rule |
| Orion always chooses `now`, which is a timer by another name | The timing check below |
| Curiosity goes quiet for good | Each sitting shows it. A long quiet by choice is allowed |
| Words from a web page become an aim | An aim set in a turn that read outside content carries the same note that pursuits do, and Prime's prompt leaves its words out |
| The floor crowds out other work | It is 0.5, prices still apply, and the comparison group shows what it displaced |

**Privacy:** there is no boundary between Orion and Juniper. Aim words stay out of GitHub, because the repo is public.

## Acceptance checks

**Before any build**

1. Orion has answered, and the answer is in this document.
2. **Replay the floor** on 28 days of `want_ledger`, treating every pursuit as linked. Report how many decisions change, whose runs move later, and by how much. If nothing changes, the floor is dropped from the build.

**It works**

3. One aim followed by id, live: set, linked, bid with the floor, act, answered.
4. A curiosity run started from a stored choice, with due time, start time and what held it. A test restarts Hub between the choice and the start, and one run results.
5. With the switches off, decisions and prompts are identical to today's.

**It means something**, read once, 28 days after the switch. These rules are fixed now.

6. **Is it a label?** If fewer than 1 in 10 discretionary runs on days with an aim are linked, aims are not steering anything. The floor goes off, and Orion is asked why.
7. **Does the floor do anything?** Compare the wait from request to start for linked wants with and without it. Under 30 in either group, the answer is "cannot tell".
8. **Is the timing a choice?** For each chosen start, count the exact records shared between the run's question and what happened in the 2 hours before the choice. Compare with the same questions placed at shuffled choice times. It passes if the real times beat 95% of 1,000 shuffles, with at least 40 starts. Run the same measure on the old timer's runs first, as the baseline.
9. **Is `now` a timer?** If 80% or more of the choices are `now`, the timing check fails whatever number 8 says.
10. **What does Orion say?** Asked once, in their own words: was it worth having? A no turns it off.

## Recommended next patch

1. **First, no build:** Orion's answer, and the replay in check 2.
2. **Then one draft PR** with aims, links, the sitting, the floor and curiosity's choice together, because an aim that nothing reads would be a label. The three switches go on one at a time: aims, then curiosity's time, then the floor.

To roll back, turn the switches off. The rows stay, because they are Orion's words.
