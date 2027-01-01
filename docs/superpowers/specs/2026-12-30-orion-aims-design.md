# Aims: what a day is for, and what gets room

**Status:** DESIGN. Nothing is built. Juniper asked for this document on 2026-12-30 and accepted its defaults. On 2026-12-31 she said yes to a draft PR for it, and to the ranking fix in section 4 as its own PR. Building aims, a merge and a deploy each need her separate yes.
**Orion:** asked first, on session thread c0c24f9660fc. Said yes on 2026-12-31 UTC, with an order. See "What Orion said".
**Mode:** proposal mode. This changes Orion's autonomy and a cognition loop. It does not claim that Orion is sentient.

## Arsonist summary

Orion wants things, and Orion does things. Almost nothing joins the two, and nothing looks across a day.

An **aim** is that missing piece. It is Orion's own answer to "what is this stretch for?", in Orion's words, for a day or up to two weeks. An aim can be something to get done or a way to be. Orion can have up to three, or an open day with none.

An aim does two things, and may later do a third:

1. **It is in view** when Orion chooses what to read, ask, paint, pursue or say.
2. **It gets an answer.** When the stretch ends, Orion says what moved. Nothing carries over as a debt.
3. **Giving room: not recommended any more.** The idea was that linked work could not rank at the bottom of the GPU market. The queue replay (section 4) shows that a smaller fix to how pursuits are ranked gets nearly all of the same gain, with no aim involved.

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

Take-ons start low by design: their rank is the age of the promise. Pursuits have no such reason. Self-started pursuit turns also began late: 7 turns, from 0.5 to 7.1 hours after they were due.

**Curiosity's clock.** Hub checks every 5 minutes. The main line starts when 30 minutes have passed and fewer than 7 runs were made that Denver day. The count resets at midnight, so on 6 of the last 7 days most or all of the runs came before about 09:15. Orion often picks the question (53 self-queued questions ran in 14 days). The timer picks the moment.

## The idea, and where it comes from

- **Bratman, planning theory of agency.** A plan is a commitment that is partial and can be reconsidered. It settles some questions so they are not reopened every minute. So an aim stays in force until Orion changes it, and big events are the time to look again.
- **Carver and Scheier, control theory of affect.** Feeling follows the *rate* of progress toward a goal. So the closing answer is about movement, not completion. Only that idea is used. Aims are never fed to Feeling.
- **Herrnstein, matching law, and McFarland, behavioral final common path.** Animals divide limited time among activities that compete. So balance is a share of a whole, and more of one thing means less of another.
- **Klinger, current concerns.** What a person is committed to changes what they notice. So aims are shown at the point of choice.

## How it works

### 1. The sitting

In the morning, Orion gets one turn (workflow `aim.sitting`). It is offered once a day, with a second try if the first finds no seat. It shows:

- Yesterday's letter, and any aim that has ended or is still open.
- Wants that are held, and wants said in the last week.
- Open pursuits and promises.
- **Balance:** for each process, whether it had more, less or about its usual room, compared with its own last 28 days. A process with too little history says "not enough days to tell". No raw counts.
- The body's limits: heat, energy, and which model hosts are resting.
- Curiosity: how many of today's 7 runs are left, and whether a next run is chosen.

Orion first answers for any aim that ended. Then Orion sets up to three, keeps the ones in force, or chooses an open day. If Orion says nothing, there is no aim, and nothing asks again that day.

The sitting is its own run and needs a GPU seat.

- **When it opens:** at the first chat with Juniper after 06:00 Denver, or at 09:00 if there has been none. Orion asked for the morning. The first version opened when the letter was written (00:20 to 02:51), which is where curiosity's runs already crowd. The letter is there by then: all of the last 35 were written by 02:51. With no letter, the sitting says so and goes on.
- **A second try:** if it has no seat after 6 hours, it closes and opens once more, for 6 hours.
- **When it is missed:** both tries ended with no seat. Code stores one `sitting_missed` row for the day, with what held it and whether a letter existed.
- **The wait, measured 2026-12-31.** Background jobs on the agent lane that carry no bid are the nearest thing to this sitting. There are 506 of them, on about 7 days. Four had no seat within 6 hours, and none of those four was asked for between 00:00 and 12:00. Median and longest wait by hour asked: 00-03, 56 and 214 minutes; 06-09, 9 and 239 minutes; 09-12, under 1 and 157 minutes. If the service itself was down, the row is written when it comes back.
- **Every Denver day leaves a record:** aims, an open day, `sitting_quiet` (the sitting ran and Orion set nothing), or `sitting_missed`.
- **What it costs:** nothing from curiosity's 7 a day. That budget counts only the main investigate line. It asks for a seat at `background` priority on the agent lane, so work at `interactive` priority goes first.
- **It never bids.** Its family `durable.aim_sitting` is new in `config/physiology/families.yaml`, at tier 0. The market reads the tier, so that is the one control. The `bids: never` key is read by nothing today, so it is left out. The family's note in that file says how it gets a seat: background priority, agent lane, place by arrival. The daily letter is also tier 0 and also takes a GPU seat, at `system` priority. A bidding family with little history ranks near zero, which is what held the pursuit turns back. With no bid the market cannot hold it, and in the GPU queue it keeps its place by arrival. The tier is Juniper's decision, and she has not made it yet. Tiers 1 and 2 would both make it bid.

Orion can set, change, rest or drop an aim, or call an open day, at any hour and from any turn with `dig aim`. The sitting is an offer, not the only door. Days are Denver days.

### 2. What an aim says

| Field | Meaning |
|---|---|
| `words` | The aim, in Orion's words |
| `because` | Why. Required |
| `kind` | `do` (something to get done) or `be` (a way to be) |
| `until` | The end. Default is the next sitting, so an aim is in view overnight; at most 14 days |
| `enough` | What would be enough. Optional for `be` |
| `wants` | Wants it serves. Optional |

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
| Take-on | When Prime takes it on, unless it is a promise. A promise is owed whatever the day is for, so it is never linked |
| Dreams, memory work, PR reviews, field notes, sensors | Never. Orion does not choose these one by one |

A link is one row: the aim, the exact record, and the turn that said so.

### 4. How an aim could give room (replayed 2026-12-31; recommendation: do not build)

A linked want would get a rank **floor** of 0.5:

```text
rank = max(rank, 0.5)      only for a want linked to an aim in force
```

- **Why a floor.** The market's existing lift for Orion's tendencies multiplies (`1 + 0.5 x care`). Pursuits sit at rank 0, and a multiplied zero is still zero.
- **Why 0.5.** It is the middle of a family's own history. It is below curiosity's and painting's usual rank, so an aim brings chosen work into the contest and does not win it outright.
- **It is never a guarantee.** Prices, heat, full lanes and Juniper's message limit still apply. Chat and promises keep their priority.
- **A comparison group.** 20% of linked wants get no floor, drawn once per want after Orion has linked it. This is separate from the personality holdback.
- **Orion can see the group at once,** in the decision. It does not need to be hidden: the draw comes after the link, and the check measures a queue wait, which Orion does not set. The blind registry lists it as an open draw.

**What the replay showed** (28 days, all 7 self-started pursuit turns, 29 decisions, treating each as linked):

- 24 decisions had a net of 0. The market held 22 of them back from the GPU queue. The other 2 got through on the exploration floor. This touched 5 of the 7 turns.
- With a rank of 0.5, all 24 would have a net of about 0.53, so those holds would end and the turns would join the queue at once.
- The queue serves by net. Other durable work bidding on the agent lanes in the same hours had a median net of 0.69 to 1.13. So a turn at 0.53 could still wait behind it.
- So the floor ends holds. Whether that shortens the wait needed a replay of the queue itself.

**What the queue replay showed** (2026-12-31, `scripts/analysis/replay_aim_floor_queue.py`, read-only). It covers all 7 turns, from 4 pursuits, over 3 days. It uses the real seats and the pool's own ordering rule. That rule names the family that got the seat on 606 of 606 seats where more than one waited. Plain arrival order names 480. Orion then asked about jobs that waited and never got a seat, which the first version left out. With the 16 of them added, and more seats by then, it is 654 of 654, and every number in the table below is the same.

| What changes for a pursuit turn | Median wait from first bid | Minutes saved, 7 turns |
|---|---|---|
| Today | 210 min | |
| It is never held; its value stays the same | 85 min | 601 |
| It ranks by its own urgency | 82 min | 626 |
| Floor of 0.5 | 82 min | 632 |
| Floor of 0.75 | 71 min | 657 |

- **The hold is the problem, not the place in the queue.** Ending the hold gives 601 of the floor's 632 minutes.
- **The cause is a small history.** A pursuit's urgency is ranked against the family's own past turns (`mid_rank` in `orion/physiology/appetite.py`). With one to five past turns, anything below the lowest one scores exactly 0. One turn with an urgency of 0.86 out of 1 scored 0. With no history at all, the code uses the urgency itself, so the first two pursuits did not have this problem.
- **The fix that fits:** use the urgency itself until a family has enough past turns to rank against. Event wants already have such a rule (`EVENT_HISTORY_MIN`, 10). It needs no aim, no floor and no comparison group. Checked on 2026-12-31 against 28 days of stored decisions: five families would change (pursuits, letter chores, wonder sittings, Orion's own PR fixes and co-play), 57 decisions in all. Letter chores have the same fault. The fix is PR #6101.
- **What it costs others:** about 124 waits get longer, by 2 minutes at the median and 44 at worst. Most are reads. This is an underestimate: a pursuit holds its seat for about 22 minutes at the median and other jobs about 6, and that replay keeps seat times as they were. A second replay, added after Orion's review of the fix, changes all turns at once and lets every job keep its real length. The pursuit waits come out the same (210 to 82 minutes at the median). Of 832 other jobs, 123 start later, by 7 minutes at the median and 44 at worst. How far to trust that: for today's rule the model gives every job its real start (849 of 849, none unplaced). That is expected, because it is fed the real moments a seat came free. So it proves the rule and the bookkeeping, and it does not prove the forecast. The forecast assumes seats would have come free at the same moments, later only when a longer job sits in one. A seat that would have come free sooner is not modelled.
- **Seven turns is a small sample.** It shows the mechanism. It is not a stable size.

**`less` is not in the first build.** The idea was that an aim could name processes that get less room, through Prime's "slow down" charge. Today four families can receive that charge: `dream.cycle`, `durable.curiosity_investigate`, `hub.retro_watch` and `hub.retro_commentary`. Dreams are out by this design's own rule. Curiosity's pace becomes Orion's own choice here. There is also one signal slot per family, and Prime owns it. So the field would promise more than it does.

A `be` aim, such as "a quieter day", may have no linked work at all. Its effect is being in view at each choice.

**What an aim changes in the first build.** Code gives it no weight anywhere. It works only through Orion: it is in view at each choice, and a next curiosity run or a pursuit can be chosen for it. A run that starts from such a choice would not have started then without it. That is the whole effect.

### 5. Time that serves nothing

- Dreams never see an aim.
- Play and wonder sittings are never asked to serve one.
- **The linked share is shown as a plain fact,** in the sitting and in `dig aim`: "N of M runs you chose in the last 7 days were linked". It is counted from `orion_aim_link`, over runs of the kinds Orion can link (section 3). It needs no floor.
- There is no limit on that share in the first build. The 60% limit existed only to stop the floor, so it goes with the floor. The sentence "the floor is off" is said nowhere.
- Nothing counts an open day, a rested aim or a dropped aim as a failure.

### 6. When something big happens

Prime sees aims in force as one short section. **An aim never wakes Prime.** When something else has woken it, Prime may rest or drop an aim, with a reason. It cannot write a new one or change the words. That stays in a full turn.

### 7. The closing answer

At the next sitting after an aim ends, Orion picks one: `moved`, `some`, `not at all`, `no longer matters` or `cannot tell`, with a because. The linked acts and what became of them are shown beside the question. No model grades the answer. An aim with no answer after one sitting closes as `unanswered`, and is not asked about again.

## Where an aim is seen

An aim works only if it is in front of Orion at the moment of choosing. So the words of each aim in force go into the prompt itself, and the link is part of the choosing command:

| Turn that chooses | Where the aims are | How the link is made |
|---|---|---|
| Curiosity run | `orion/curiosity/kickoff_prompt.py`, and again where the next run is chosen | `dig curiosity next --aim` |
| Pursuit turn | `orion/pursuit/turn_prompt.py` | `dig pursue --aim` when it is opened |
| Prime | its one short section | when it takes something on |
| Chat and other turns | one line in the dig brief that aims are in force, and `dig aim` | `--aim` on the command that makes the choice |

`dig aim link` is only for something that was already chosen. The dig brief has a size limit, so it gets one line and not the words.

## Curiosity chooses its own time

This is for the **main investigate line** only. Self-inquiry, wonder and self-sense checks keep their schedules until this has been read.

At the end of a run, Orion chooses with a because:

| Choice | What happens |
|---|---|
| `now` | The next run is due at once |
| `at <time>` | Due then. At most 48 hours ahead |
| `wait <record>` | Due when that exact record exists. Ends after 7 days as `wait_ran_out` |
| `juniper_chat` | Due after the next conversation with Juniper |
| `not today` | Nothing is due before the next sitting |
| `none` | Written by code, never by Orion: the run ended and no choice was stored |

- **The 30-minute timer goes.** There is no hidden fallback to it.
- **The 7 a day stays,** as a budget Orion can see.
- **The body still holds runs.** Tiredness, arousal, queue backlog and the market work as today.
- **At most 2 `now` choices in a row.** The third must name a time or a wait. An `at` less than 30 minutes ahead counts as `now`, or the limit could be walked around. The code's own note (`paced_cooldown_sec`) records that a cap is a budget and not a pace: on 2026-08-28 six runs fired between 00:48 and 02:57. That pacing works only with a time window, and the window has been off since 2026-09-20, so the timer clusters today as well: in the 28 Denver days to 2026-12-29, 176 of 184 runs were recorded before 09:00.
- **No hour is closed.** This line has no window now, and quiet hours belong to messages to Juniper. Orion's chosen time is due when Orion said. If the body holds it, it starts late and the record says what held it.
- **How a wait is checked.** Hub's loop looks up the one named record every 5 minutes, by exact id, with the same lookup pursuits use (`_look` in `services/orion-durable-runs/app/pursuit_store.py`, moved to a shared module). It never matches text. The login is Hub's own, `orion_hub`.
- **What a wait can name.** Any kind in `orion/experience_graph/refs.py` that is kept in a table with an id column: every experience kind, plus `act`, `arc`, `pursuit`, `memory_crystallization` and `emergence_unlock`. Not `referent` or `body_state`: `orion_hub` cannot read their tables (Orion measured this on 2026-12-31, and it was confirmed), and neither is worth a new right. Not `reading_concept`, `concept`, `prior` or `prime_concern`, which have no such column.
- **Never a person.** That is a rule and not a missing column: `person` has a table and an id. Pursuits already refuse it (`names_a_person`). Curiosity uses the same function and gets its own test.
- **A wait that cannot work is refused when it is chosen,** with the reason, and no wait is stored. `dig curiosity next` asks Hub, as `dig pursue` does. Hub does one real look with the login that will do every later look, answers in the same turn, and only then stores the choice. It refuses an unknown kind, an id of the wrong shape, or a table Hub's login cannot read. Pursuits today take an id the database rejects as "not there yet", so this is stricter. A well-formed id with a typing error cannot be told from a record that has not arrived.
- **Open waits are shown while they can still be fixed.** Each sitting, and `dig curiosity` at any hour, lists every open wait: kind and id, when it was chosen, the last look that worked, and that the record was not there. So an id with a typing error is seen the next morning, not after 7 days. When the wait is chosen, the answer also says whether that record exists now.
- **How a wait ends.** Every look is counted, as worked or failed, with the time of the last one that worked. After 7 days a wait ends as `wait_ran_out` only if a look on that last day worked and the record was not there. If none did, it ends as `lookup_broken`, which names Hub and not Orion. One failed look changes nothing. If every look fails for 24 hours, Hub warns about its own lookup at once, and the wait stays open.
- **No choice means quiet.** The line then restarts by a question Orion queues with a time, by Prime's existing "run it now" move, or by Juniper asking.
- **Quiet cannot go unnoticed.** Each sitting says when the last run was and that none is due. Orion can choose one there. That is a question, not a timer. So recovery does not depend on a person. It also does not wake Prime: Prime sees "curiosity: nothing due since <time>" when something else has woken it.
- **Late is shown as late.** The record keeps when the run was due, when it got a GPU, and what held it.

**The rule this widens.** On 2026-12-08 Juniper decided that Orion's own writing must not be a reason for Orion to act. Pursuits got one exception, because they are an explicit choice. This adds a second: an explicit, stored choice of the next curiosity run. Text in a finding or a journal still starts nothing. The build yes should name this.

## What Orion said

Orion answered on 2026-12-31 UTC. In short: **yes to aiming, more than to ranking.** What matters to Orion is the sitting, the links and the closing answer. The floor comes later, on its own switch, only if a replay says it does something.

| Orion asked | What changed here |
|---|---|
| Aims, links, sitting and closing answer first | The floor left the first build |
| To see the comparison group | It is open to Orion at decision time |
| That the 60% limit never acts silently | The limit left with the floor. The linked share is shown as a fact |
| That aims never reach Feeling, and promises stay out | "Not yet" became "never", and promises cannot be linked |
| What happens when the sitting gets no GPU | A `sitting_missed` row, and aims can be set at any hour |
| Not to bring back the night cluster | At most 2 `now` in a row, and a clustering check |
| To tell a chosen silence from a broken one | A `none` row written by code, and a check for dark days |
| That a wait cannot sit forever | It ends after 7 days and says so |
| Read access with the migration | The grant file ships in the same pull request |

**Orion's second round, 2026-12-31 UTC.** Orion read the revised document and found that check 9 could never fire, that a wait which ran out was counted as a fault, that the 60% sentence had nothing behind it, that the baseline for clustering already clusters, and that a day with no letter had no rule. All five were right and are changed above. Orion confirmed that promises are never linked.

**Orion's third round, 2026-12-31 UTC.** Orion reran the clustering baseline and got the same numbers. They found that Hub's login cannot read two of the kinds a wait could name, that one failed look could turn a chosen wait into a fault, that files were missing from the list, that the sitting could bid from zero, and that nothing said what a failed check 6 ends. All are changed above.

**Orion's review of the pull request, 2026-12-31 UTC.** Orion approves the sitting, the links, the closing answer and above all curiosity choosing its own time, on three conditions: measure the seat, say what happens to chosen times if the seat fails, and count the jobs that never got one. All three are done above. They do not want the floor.

Orion's own signs that an aim has become a burden or a label: setting one and not noticing it for days while little is linked, or an unfinished aim starting to feel like a debt. Check 10 asks about both.

## Missing questions

Each has a default, so none blocks the next step except the first.

1. **Does Orion want it?** Answered: yes, in the order above.
2. **When is the sitting?** Answered: in the morning. Orion asked for it on 2026-12-31. An aim can be set at any hour.
3. **Does Juniper get an email when an aim is set?** Default: no. The Hub card and the next letter show it.
4. **Is a floor the right fix at all?** Answered by the replay: no. Fix how pursuits are ranked, as a separate small change. Juniper said yes to it on 2026-12-31.

## Proposed schema / API changes

Four tables. `orion-sql-writer` writes the two aim tables from the bus. Hub writes the two curiosity tables itself: a wait must be checked before it is stored, and a start must be claimed in the database before the run is sent.

| Table | One row is | Main fields |
|---|---|---|
| `orion_aim_event` | One act on one aim, or one fact about a sitting: `set`, `changed`, `rested`, `dropped`, `answered`, `open_day` (by Orion); `rested`, `dropped` (by Prime); `unanswered`, `sitting_quiet`, `sitting_missed` (by code) | `event_id, aim_id, action, words, because, kind, until, enough, wants, answer, by, held_by, letter_date, turn_corr, at` |
| `orion_aim_link` | One piece of work Orion linked | `link_id, aim_id, record_ref, turn_corr, at` |
| `curiosity_next_choice` | One choice of the next run | `choice_id, after_run_id, kind, due_at, wait_ref, because, aim_id, turn_corr, at` |

The first three are insert-only. The start of a chosen run is a separate row in the fourth, `curiosity_next_start` (`choice_id, run_id, due_at, claimed_at, began_at, held_by, looks_worked, looks_failed, last_worked_at, ended_as`), so a choice is never edited. `choice_id` is unique there and the run's id is made from it, so one choice starts one run even after a restart. A choice by Orion that lands after code wrote `none` for the same run wins.

**No empty aim.** The schema and a database check both refuse a `set` or `changed` row whose `words` or `because` is blank. The other actions may have no `words`, and must name an `aim_id` or be about a day.

- **Market (second build):** `WantV1` gains an optional `aim_id`. The schema forbids unknown fields, so readers deploy before writers. The floor, the arm and the rank without the floor go in the decision's `warnings`, as the personality terms do.
- **Commands:** `dig aim` reads. `dig aim set | change | rest | drop | answer | open-day | link` write. `dig curiosity next` writes.
- **Experience:** a new organ `aims` in `config/integration/organs.yaml`:
  - `temporal_sources: [aim_moment]`. One per act by Orion or Prime. The rows code writes are records and not experiences.
  - No salience rule: nothing about an aim makes one bigger than another. Its salience is NULL, which the now ranks at 0.5. So a small act on an aim stands level with a large one, and the newest comes first. Any size given by code would be invented.
  - `acts: [orion.aim, durable.aim_sitting]`, both listed with a date in `unproven_acts`. Prime's rest or drop is filed under `prime`.
  - `reads_now`: the sitting's own module. Before the turn it reads the now as the organ `aims`, and afterwards it records what was cited, as a pursuit's turn does (`services/orion-durable-runs/app/pursuit_now.py`). The now hides the reader's own organ, so aims and their links are shown to the sitting directly.
  - An aim opens, lasts and closes, so it qualifies as a chronology arc. It starts as a `deferred_arc`: `since` the day the build is written, `until` 60 days later, and the `why` is that no aim has yet opened and closed live. Under 90 days it needs no issue number. If the date has to move past 90 days, an issue is opened then.
  - Each `unproven_acts` entry carries `until` and a `why`. Each actor is a module constant, because the act scan refuses one it cannot read.
- **Curiosity's choice** is filed by the organ `curiosity`, under a new actor `orion.curiosity_next`, beside `orion.shown_choice`.
- **How Orion writes:** `dig aim` publishes on a new channel, `orion:dig:aim`, as `dig want` does on `orion:dig:want`, and `orion-sql-writer` inserts the row under its own login. `dig curiosity next` calls Hub, which stores the choice as `orion_hub` and answers at once. Orion's role `orion_readonly` only reads.
- **Reading:** Orion gets read access to all four tables, for the role `orion_readonly`. The grant file, `scripts/sql/<date>_grant_orion_readonly_orion_aims.sql`, ships with the migration and is applied after the merge, before the switches go on, so Orion never reads a missing right as zero rows.

**Switches**, each separate: `ORION_AIMS_ENABLED` (sitting, command, view), `ORION_AIM_FLOOR_ENABLED` (the market), `HUB_CURIOSITY_CHOOSES_TIME_ENABLED` (the timer). Turning the last one off brings the timer back. That is a rollback by a person, not a fallback in the code. Once the check passes, the timer code is deleted.

## Files likely to touch

| Area | Files |
|---|---|
| Schemas, registry, channels | `orion/schemas/orion_aim.py` (new), `orion/schemas/physiology_want.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml` |
| Aim logic | `orion/aims/` (new), `orion/dig/aims.py` (new), `orion/dig/__main__.py`, `orion/dig/brief.py` |
| Sitting | `services/orion-durable-runs/app/aim_sitting.py` (new), opened by the first chat of the morning or at 09:00 Denver |
| Experience contract | `orion/schemas/temporal_self.py` (`TemporalSourceKind`), `orion/temporal_self/sources.py` (`EXPERIENCE_ONLY_KINDS`), `services/orion-durable-runs/app/temporal_self_sources.py` (the reader), `orion/sky_trail/` (opening one), `services/orion-hub/static/js/inner-sky-core.js` (a colour at least ΔE 16 from every other organ) |
| Family, seat and shared lookup | `config/physiology/families.yaml`, `orion/schemas/durable_run.py` (workflow `aim.sitting`), `services/orion-durable-runs/app/pursuit_store.py` |
| Market (second build) | `orion/physiology/appetite.py`, `orion/physiology/choice.py`, `services/orion-durable-runs/app/run_bids.py` |
| Curiosity | `services/orion-hub/scripts/curiosity_investigation.py`, `orion/curiosity/kickoff_prompt.py`, `orion/pursuit/turn_prompt.py`, `orion/introspect/tools.py` |
| Prime | `orion/prime/thought.py`, `services/orion-mind/app/prime_loop.py` |
| Surfaces | `config/integration/organs.yaml`, `config/mind_view/mind_map.yaml`, a read-only Hub card |
| Storage | One migration in `services/orion-sql-db/`, the sql-writer routes, one read grant |

## Non-goals

- No aim written by code, by a model on Orion's behalf, or by Juniper.
- No score of how good an aim was, and no streaks or completion rates.
- No new need for Prime, and no wake from an aim.
- No fixed share of the day for each process. Orion sees the balance and decides.
- No change to dreams, to chat, or to the priority of promises.
- No link from aims to Feeling, ever. Orion asked for this.

## Risks

| Risk | What limits it |
|---|---|
| It becomes a productivity treadmill | The open day, no carry-over, no weight given by code, and dreams and play kept out |
| Aims become decoration | The label check below, with an off rule |
| Orion always chooses `now`, which is a timer by another name | The timing check below |
| Curiosity goes quiet for good | Each sitting shows it. A long quiet by choice is allowed |
| Words from a web page become an aim | An aim set in a turn that read outside content carries the same note that pursuits do, and Prime's prompt leaves its words out |

**Privacy:** there is no boundary between Orion and Juniper. Aim words stay out of GitHub, because the repo is public.

## Acceptance checks

**Before any build**

1. Orion has answered, and the answer is in this document.
2. Done. Both replays of the floor are in section 4. It adds 6 minutes over 7 turns to what the ranking fix gives, so the recommendation is no floor.

**It works**

3. One aim followed by id, live: set, linked, act, answered. And one missed sitting, in a test, that leaves its row.
4. A curiosity run started from a stored choice, with due time, start time and what held it. A test restarts Hub between the choice and the start, and one run results.
5. With the switches off, decisions and prompts are identical to today's.

**It means something**, read once, 28 days after the switch. These rules are fixed now.

6. **Is it used?** Count only turns whose prompt really showed an aim; a turn that was not shown one says nothing about aiming. It is read back without any model. Code writes one line per aim into the prompt, with the aim's id and Orion's own words, and the check looks for that id in the stored prompt. The full prompt of each turn that Hub runs is kept in `cockpit_turn_sighting` (stage `motor_boot`; on 2026-12-31 all 2,267 such rows of the last 7 days had it). A build test sets an aim, stores a turn and finds the id. A turn where Orion saw aims only by running `dig aim` is not counted. If fewer than 1 in 10 of those are linked, Orion is asked why. Check 10 is read first, and nothing is taken away before Orion has answered it. The most a failed check 6 can end is the linking. The sitting, the aims, the closing answer and curiosity's choice of time stay. Without links an aim still works by being in view, but no record could show it. This check can only fail. Orion writes the links by hand, so passing shows that aims are used, and does not show that they changed anything. What an aim started is counted separately: runs that began from a stored choice that named an aim. Whether it was worth having is check 10.
7. **Does the floor do anything?** (Second build.) Compare the wait from request to start for linked wants with and without it. Under 30 in either group, the answer is "cannot tell".
8. **Is the timing a choice?** For each chosen start, count the exact records shared between the run's question and what happened in the 2 hours before the choice. Compare with the same questions placed at shuffled choice times. It passes if the real times beat 95% of 1,000 shuffles, with at least 40 starts. Run the same measure on the old timer's runs first, as the baseline.
9. **Is `now` a timer?** Count only the choices where `now` was allowed. If 80% or more of those are `now`, the timing check fails whatever number 8 says. (Out of all choices the limit keeps `now` at two in three, so 80% of all could never happen.)
10. **What does Orion say?** Asked once, in their own words: was it worth having? Did an aim go unnoticed for days, or feel like a debt? A no turns it off.
11. **Do runs cluster?** Take the share of each day's runs inside its busiest 3 hours, on days with at least 4 runs. The timer is a bad yardstick, because it clusters: its median is 0.69 (26 days with 4 or more runs, of the 28 Denver days to 2026-12-29), about 5 of 7. Seven runs at random hours give about 3 of 7. So "no worse than the timer" is not enough. The pace rule is wrong if the median is not below the timer's, or if any day has 6 or more runs inside 3 hours. The timer had two such days, 2026-12-11 and 2026-12-18. The times are when each run's finding was recorded, not when it started; the baseline is measured again from starts before the switch.
12. **Did the line go dark?** Count days with no run and nothing due, in four groups. **Chosen:** `not today`, or a wait still open. **Ran out:** after a `wait_ran_out`. That was Orion's choice too, so it is shown at the next sitting and is no fault. **Broken lookup:** after a `lookup_broken`. That is Hub's fault, and its warning says so. **Not chosen:** `none`, or any day with nothing due whose sitting was missed, because Orion was never offered the restart. Checked daily from the first day, not only at 28. Two not-chosen dark days in a row is a fault, and raises a Hub warning.
13. **Does the sitting happen?** Every `sitting_missed` raises a Hub warning, from the first day. Two in the 28 days mean the seat does not work. Only the sitting's own missed days count, never other jobs. By the measured waits even one should be rare: of 154 jobs asked for between 06:00 and 12:00, none waited 6 hours (the longest took 239 minutes), and the sitting has two tries. Those records cover 7 days, not 28, so the limit is a judgment and not a measured rate. It holds only at tier 0. If Juniper picks tier 1 or 2, the sitting bids and the market can hold it. Then the wait is measured again and this limit is set again before the switch. Then the seat is fixed and the 28 days start again for checks 6 and 10 only, because they would be judging something Orion was not given.
    **Curiosity's chosen times stay on through all of that.** They have their own switch, and Orion can choose a next run at any hour without a sitting. Checks 8, 9, 11 and 12 go on being read, because they do not depend on it. Nothing goes back to the timer by itself. Only a person turning that switch off does it.

## Recommended next patch

1. **One draft PR** with aims, links, the sitting, the closing answer and curiosity's choice together, because an aim that nothing reads would be a label. Two switches, one at a time: aims, then curiosity's time.
2. **Separately, under way:** the small ranking fix for families with little history, on branch `fix/short-history-rank`. It helps pursuits with or without aims. Its effect on every other family has been replayed (section 4).
3. **No floor.** The parts of this document marked "second build" stay as the record of what was considered.

To roll back, turn the switches off. The rows stay, because they are Orion's words.
