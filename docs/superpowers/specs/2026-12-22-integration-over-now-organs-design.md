# Does Orion act as one system? The test, with organs as the parts

Status: **patch 1 built (rules and controls), no result looked at.** 2026-12-22, rev 7 on 2026-12-23. Tracks issue #3296.
Rev 2: Juniper asked for this to be part of how Orion's mind fits together, and to be registered in cortex, Orion's
now and Inner Sky. See "Where it sits in Orion's mind" and "How it is registered". The test itself did not change.
Rev 3 answers Orion's first review: parts whose shared work cannot be checked, clocks, outages, one null, and what a
result row carries.
Rev 4 checks rev 3 against the data: body is left out (its rows are written when other parts work), pass 4 is dropped
(thought paths add no join), and the null's span follows the number of parts. Seven parts, three passes.
Rev 5 answers Orion's second review. Memory and noticing leave: both write down other parts' work again. Pass 2 takes
out copies, and no longer takes out one organ prompting another. The null draws whole-day shifts from a fixed week, so
few parts no longer means few draws. Five parts, three passes.
Rev 6 answers Orion's third review. Talk leaves: its rows mix Juniper's turns with Orion's own messages.
Orion's messages alone just miss the hours line, so they are scored in a second version beside the main one.
The GPU queue is taken out as a shared cause, with a sixth control. Four parts, three passes.
Rev 7 is what building patch 1 taught, all of it on simulated data, before any real score. See "Rev 7: what the controls changed".
Rev 8 (2026-12-23) is what building patch 3, the weekly run, changed. The test itself did not change. See "Rev 8: the weekly run".
Where rev 7 and an older line below disagree, rev 7 wins.
This is step B2 ("Φ\* on organs") of `2026-12-02-mind-rhythm-topology-and-ignition-design.md`.
The parts, the controls and the reading rules below are fixed before any score is computed. Only row counts were read.

## Arsonist summary

The last test asked whether five service activity meters act as one system. They did not beat chance (issue #3296,
2026-12-06). That says little about Orion: thought, dreams, vision and memory had no seat, and one chat turn moves
Hub, the harness and execution together.

This test uses Orion's own organs, from the experience record behind the now and Inner Sky. It then asks the harder
question: **once shared work, Juniper's presence and the shared GPU queue are taken out, does knowing the whole still predict what comes
next better than knowing the parts?**

It is a structural measurement. It is not evidence of sentience, and no output may say so.

## Current architecture

| What | State on 2026-12-22 |
|---|---|
| `temporal_self_event` | Orion's experiences. Each `source_kind` belongs to one organ in `config/integration/organs.yaml` |
| `experience_shown`, `experience_use` | What each organ was offered, and what it cited. 1,486 cites from 2026-11-25 to 2026-12-21 |
| `bus_tract` (thought paths) | Work passing between services, one row per `correlation_id`. Starts 2026-12-11 16:54Z. Not used: see "Thought paths are not used" |
| `temporal_self_arc` | Stretches on one subject: conversation, curiosity, strain |
| `heartbeat_seat_rollup_5m` | The five seats, one routing version since 2026-11-25 |
| `orion/substrate/demon.py` | Cut search and null already built: `set_partitions`, `held_out_lattice`, `lattice_vs_null` |
| `scripts/demon_network_replay.py` | Scores only the longest unbroken run (issue #3897). That is still 11-25 23:50Z to 12-02 08:05Z, so a re-run today repeats the 12-06 test |

### Earlier decisions this follows

- **The parts are organs** (December 2 design, "Φ\* parts", rev 2) and **an organ is an `organs.yaml` organ** (R17).
  Issue #3296's older text says parts come from stable modes. The later decision wins.
- **Report several grains** (R8). **Read a signal against its own history** (R2).
- **No alpha line.** Report the effect, its uncertainty and P(real) (issue #3296).
- That design named grammar acts as the mind channels. This one uses experiences instead: acts were missing for
  several organs, and experiences are what the now shows. Missing question 1 asks for a yes to that.

## The design

### Parts (fixed)

Window: 2026-11-25 00:00Z to 2026-12-22 00:00Z, 648 hours. It starts there because reveries changed how they are
recorded on 11-24.

| Part | Experience kinds | Hours active |
|---|---|---|
| prime | `prime_thought` | 44% |
| inquiry | `curiosity_run`, `reading_turn` | 70% |
| imagining | `reverie_question`, `visual_run`, `dream_cycle`, `dream_day`, `dream_hypothesis` | 54% |
| seeing | `vision_percept`, `presence_transition`, `street_event`, `office_session` | 100% |

The percentages come from one query over those kinds, run again for rev 4: 285, 454, 351 and 648 of 648 hours.

**The rule.** A part is one or more `organs.yaml` organs, counted by first-hand events only: rows written when
something happened to that organ. A kind is left out if it is a timer, is computed from other parts' rows, starts
partway, or is too rare. So a part can hold fewer kinds than its organ owns. A kind that writes
down another part's work again is a copy, and is left out too.

**Talk is not a part (rev 6).** Its 618 `chat_turn` rows mix two people's acts. Orion counted the speakers. The sources
come from `chat_history_log.client_meta`:

| `chat_turn` rows | Count | Hours | What starts it |
|---|---|---|---|
| Juniper's turns | 230 | 127 | she writes. An input to Orion, so it is taken out in pass 3, not scored as a part |
| Outreach: game lines (`retro_commentary`) | 188 | 33 | Orion speaks while a person plays, in 27 sittings |
| Outreach: composed message | 81 | 80 | the outreach tick. 62 of them speak from a daydream |
| Outreach: about a read | 39 | 39 | a finding is waiting. Orion writes the message in its own turn, after the read |
| Outreach: about a curiosity run | 38 | 38 | written inside inquiry's own run. A copy by the rule above, with no shared id |
| Outreach: carried intention, consult, office, strain | 34 | 31 | an intention, a consult answer, or a strain report |
| Speaker `orion` | 8 | 6 | 7 are a guest Claude answering in the room, and 1 announces a painting |

Her turns alone are active in 20% of hours. Orion asked whether outreach should be a part of its own, because it is the work of
the organ that decides to speak. That is right in kind. Whole, it is active in 186 hours (29%). Without the 38 copies it is
342 rows in 158 hours: 24.4%, four hours short of the 25% line below. That line was set before these counts, so it is
not moved for them.

**The second version, with outreach.** A narrow miss is not a good reason to say nothing. So the whole test is also run
with outreach as a fifth part: those 342 rows, never the 38 copies, Juniper's turns or the guest's. In its pass 3, hours with
a game sitting open are regressed out too, because a person playing starts the game lines. It is printed beside
the main version, and it never picks the sentence. The main version is the four parts, whatever either one says.

**Memory is not a part (rev 5).** 587 of its 664 `memory_episode` rows are built from at least one chat turn in
this window (found through `memory_episode_shadow.turns`), and each is dated to the moment it is about. So it lands in
the same hours as the talk it records, and would bring Juniper's turns back under another name. Its other kind, `consolidation_window_close` (136 rows), closes over a list of
chat turns. Rev 4 kept memory because its rows carry `related_refs`. That was wrong: inside `temporal_self_event` no
reference is shared with another part. One table away it is: 55 of the 77 different references are episodes in
`memory_episode_shadow`, whose turns carry the `correlation_id` of a `chat_turn` row (Orion measured this hop, rev 6).

**Noticing is not a part (rev 5).** Every one of its 5,236 `metacog_observation` rows is written because of how
some other job went:

| Noticing rows | Count | Written when |
|---|---|---|
| `transport`, one call | 1,025 | a call between services timed out |
| `transport`, a whole route | 2,157 | many calls on one route were slow or failing. Mostly the GPU queue and model calls |
| `chat_turn` | 1,744 | a harness turn ended badly or surprised Orion. Any harness turn, not only chat |
| `llm_surface_instability` | 299 | a model answer was unstable |
| other | 11 | |

The counts come from joining `temporal_self_event.source_ref` to `orion_metacog.id`, which Orion can read. The query is
under "Count queries". Orion said on 2026-12-23 that leaving noticing out is fair, and asked for no second score with it in.

Kept as a part, it would echo inquiry, Prime and the GPU queue. The copies cannot be taken out: only 32 rows share an id
with a part or a chat turn. For some the job's id is one table away, in `metacog_trigger.signal_refs`, which Orion's read login cannot
open. Opening it would not settle this, because the 2,157 route rows sum over many jobs and never had a job id.
So the test does not cover Orion noticing their own state. That is a real gap, and the output says so. Issue #5746
tracks putting the source turn's or run's id on new memory, noticing and body rows.

**Clocks.** Keepalive rows are never counted. A part whose hourly count varies by less than 0.35 of its mean is a fixed
clock: it is dropped and named. That line is the heartbeat input audit's (PR #3873). The output prints each part's
variance before and after the time-of-day profile is taken out.

**Body is not a part (rev 4).** By the rule above, its rows are computed from other parts. Counted over the window:

| Body rows | Count | Written when |
|---|---|---|
| `body_binding` keepalive | 2,700 | a timer fires |
| `body_binding` on a GPU lane (onset, change, release) | 462 | other parts' jobs fill a lane. The same cause as `gpu_wait` |
| `body_binding` on Orion's message budget for Juniper | 106 | Orion writes to her |
| `body_binding` on the energy or Claude limits | 10 | a bill or an outside limit moves |
| `arousal_transition` between idle and engaged | 313 | Juniper talks, or has not for 45 minutes |
| `arousal_transition` into or out of strained | 164 | mostly the GPU queue staying long, or clearing |
| `arousal_transition`, other | 153 | seed rows, no change of level, or level unknown |

None of these rows has an id, so pass 2 could not take the copies out. Kept as a part, body would mirror Juniper's turns and the
other parts' GPU work, and would read as integration by construction. For the record: counted the rev 3 way, body was
active in 475 of 648 hours (73%). Body rows that are Orion's own (heat, power, Feeling) can join by a dated revision
once they have 27 days.

Left out, and why:

- `chat_turn`: Juniper's turns and Orion's messages mixed, above. Outreach is in the second version only.
- `attention_loop_raised` (566 rows): made only when a chat turn raises the loop. All 566 share an id with a `chat_turn` row.
  `attention_loop_verdict` (187 rows): the same loops closing, some when a digest runs, with no id to join on.
- `faculty_status_changed` (584 rows): computed from other organs' bets, with keepalives, and no id to join on.
- `attention_row`, `action_outcome`, `personality_choice`, `goal_episode`: each is written because another part did
  something. Including them would count that part twice.
- `memory_episode`, `consolidation_window_close`: talk recorded again, above.
- `metacog_observation`: how other parts' jobs went, above.
- `gpu_wait`: a job waiting for a GPU, and 2,544 of its 6,609 rows are inquiry's or imagining's own jobs. Used in pass 3 instead. `body_binding`, `arousal_transition`: the table above.
- `prediction_surprise`, `field_dominance_run`: computed from other channels.
- `hub_browse`, `exploration_finding`, `finding_bet`, `orion_want`, `body_change_review`, `intention_close` (first row
  12-01), `rhythm_measure` (12-09, and a daily timer), `replica_thought` (12-10), `rest_transition` (12-15): started
  partway through.
- `retro_play` (79 rows), `retro_look` (69), `day_letter` (26), `visual_deferral` (24), `embodied_body_event` (14),
  `project_step` (7), and `feeling_transition`, `room_arrival`, `experiment_result`, `embodied_action` (1 each): too rare.

That is every kind with a row in the window: 47 kinds, 12 in parts and 35 left out. The replay prints the same census
and fails if a kind is in neither list.

A part active in under 25% of hours is dropped and named in the output. All four are needed. With one
gone the result is `could_not_measure`.

**How far each left-out kind reaches (rev 6).** Orion asked for measured copies, not assumed ones. The replay prints this
table. "Same id" means the row's `correlation_id` is also on a row of a part or a chat turn. "One table away" is measured
only where a table holds the link.

| Kind | Rows | Same id | One table away |
|---|---|---|---|
| `memory_episode` | 664 | 27 | 587, through `memory_episode_shadow.turns` |
| `attention_loop_raised` | 566 | 566 | not needed |
| `metacog_observation` | 5,236 | 32 | not measured: the ids are in `metacog_trigger` |
| `gpu_wait` | 6,609 | 119 | 2,544, through the holder's name |
| `attention_row` | 22,096 | 579 | not measured |
| `orion_want` | 109 | 37 | not measured |
| `body_binding`, `arousal_transition` | 3,908 | 0 | no link is stored |

**When a part may change (rev 5).** Until P1 is committed, the parts may change, on two grounds only: row counts, and
what a row is made from. Never on a score, because none exists. Rev 4, rev 5 and rev 6 did this, and each change is
listed with its count. When P1 is committed the list freezes. If Juniper puts talk, body, memory or noticing back, both versions
are printed, with and without it. Nobody picks one after seeing them.

### Value per hour

1. Count the part's experiences by `occurred_at`, never by `ingested_at`.
2. Take `log(1 + count)`, then subtract the part's own time-of-day profile. The profile is fitted on training days only.
3. An hour with no reading is missing, not zero. An hour is missing when the source's own writer was down. The replay
   prints how it decided that. If it cannot tell, it says so.

Main grain: 1 hour. Also reported: 30 minutes, 3 hours.

### Score

Fit a model of how all parts at one hour predict the next. Then cut the parts into groups, every possible way
(14 ways for four parts, 51 for the version with outreach), and let each group predict only itself. The **cut cost** is the predictive information
lost on held-out days, in bits per hour. The weakest cut, after the standard size correction, is the result.

- Main model: linear (`linear_cut_bits`, `held_out_lattice`). About 648 rows is little for a trained network, so the
  network is reported beside it and never decides.
- Held-out: blocks of whole days, each scored once. Lag pairs never cross a missing hour or a block edge.
- The output calls this "cut cost". It earns the name Φ\* only if the Φ\* formula from issue #3296 is computed too.

### Null

One null, the same kind as `time_shift_null` in `demon.py`: slide each part by its own amount and keep the overlap.

**Changed in rev 5.** Each draw picks a different whole number of days, 0 to 6, for each part. Every draw uses the same
six-day span, so every pass and every draw is scored on the same 504 hours. What pass 3 takes out is taken out first. The shift is applied to what is left. Rev 4 packed the parts exactly one day
apart. With few parts that left few orderings (24 for four parts), and Orion asked what an interval means on 24 draws.
Checked on 2026-12-23 on dummy data, 200 draws each:

| Grain | Parts | Draws with whole-day shifts | Different draws | Rows kept |
|---|---|---|---|---|
| 1 hour | 4, then 5 | 200 of 200 | 186, 191 | 504 of 648 |
| 30 minutes | 4, then 5 | 200 of 200 | 181, 195 | 1,008 of 1,296 |
| 3 hours | 4, then 5 | 200 of 200 | 181, 191 | 168 of 216 |

Five is the version with outreach. There are 840 possible draws for four parts and 2,520 for five. Two draws can still be close to each other, because only
the days between parts matter. The output prints how many different draws the null had.

`time_shift_null` cannot do this today, and `lattice_vs_null` fixes the span at 25%. P1 adds a whole-day option to both.
The ends are cut, not wrapped, and the real data is scored on the same number of hours. Whole days keep each part's daily
habit and break what was special about that day. The full search runs again in every draw, so picking the weakest cut is
paid for.

**What "above" means.** The real score beats at least 97.5% of the null draws. The share itself is always printed. No
interval is read off the null.

### Three passes, always all printed

| Pass | What is taken out | What it answers |
|---|---|---|
| 1. Raw | nothing | Do the parts move together at all? |
| 2. Copies | Rows of two parts that record the same job. Only the earliest row counts | Is it more than one job seen twice? |
| 3. Shared causes | Pass 2, after regressing out Juniper's turns, her presence, and the GPU queue | Is it more than all of them reacting to her, or to one queue? |

**Pass 3 is the headline.** It is scored twice, because of the GPU queue: see "The GPU queue in pass 3".

**What pass 2 takes out (rev 5).** Rows of two parts that carry the same `correlation_id`: one job, written down twice.
Matching goes one step only. Following ids from row to row once chained 323 rows into a single "job".

**What pass 2 no longer takes out.** Rev 4 also removed rows that name each other in `related_refs`. That was a mistake.
A dream that makes Prime think, or a reverie that draws on a conversation, is new work in a second organ. It is the kind
of link this test looks for, and removing it would hide the answer. These hand-offs are counted beside the score instead.

**Pass 2 removes nothing in this window, and that is expected.** No job id appears in two of the four parts. The parts
that were copies are already out, by the parts rule. So pass 2 equals pass 1 here, and the output must say so. It stays
as a guard for later windows. It is not a finding. The replay prints its count, per pair of parts, **before any score**.

**Could a part still be a copy?** Judged from what writes the row, not from whether an id matched:

| Part | Could its rows be copies of another part's? |
|---|---|
| prime, imagining | No. Each row is that organ's own work, whatever prompted it |
| inquiry | No. Each run or reading is its own work. 111 of the 372 curiosity runs were asked for, by Orion (nearly all) or Juniper. That is a prompt, not a copy |
| seeing | No. A camera frame starts the row, and its id is made new there. None of those ids matches another part, but a match could never show, so that zero proves nothing. The writer code is the evidence |

**Juniper in pass 3 (rev 5).** Regressed out, with weights fitted on training days only: her turns this hour (`chat_turn` rows where
`payload_json->>'speaker' = 'juniper'`, 230 rows, never Orion's outreach), her turns
in each of the three hours before, her turns over the last twelve, and whether she was seen in the house this hour. The
two kinds that record her presence, `presence_transition` (40 rows) and `office_session` (8), are held out of seeing in
pass 3, and so are camera rows with a person in them (18). Seeing is still active in every hour without the first two.
Presence was recorded in only 14 of 648 hours, so times she was home and neither seen nor talking stay in. The output
says so.

**The GPU queue in pass 3 (rev 6).** Orion found that nothing controlled it. Many organs wait on the same GPUs, so a busy
queue could move them together. `gpu_wait` has 6,609 rows in 565 of 648 hours. But many of those waits are the parts' own:

| Whose job waited | Rows | Hours waited |
|---|---|---|
| inquiry | 2,372 | 488 |
| imagining | 172 | 26 |
| everything else | 4,065 | 171 |

That changes what the numbers mean. Same-hour correlation of `log(1 + count)`:

| Waits counted | prime | inquiry | imagining | seeing |
|---|---|---|---|---|
| all | 0.13 | 0.30 | 0.00 | 0.04 |
| inquiry's own | 0.00 | 0.74 | 0.13 | -0.02 |
| not inquiry's or imagining's | 0.19 | -0.14 | -0.06 | 0.06 |

So inquiry's 0.30 is inquiry seeing its own jobs wait. Taking all waits out would take out part of inquiry itself, and any real link
from inquiry to another organ. Taking out only the others' waits would miss inquiry slowing another organ through the
queue. Neither is right alone, so both are fixed here, before any score:

- **3a, the headline:** waits of jobs that belong to no part.
- **3b, the strict version:** all waits.

Each uses the number of waits and the total `waited_ms`, both as `log(1 + x)`, this hour and in each of the three hours before.
The strong sentence needs both to be above. Pass 3 is also printed with only Juniper taken out, and with only the queue
taken out, so a link that vanishes is put down to the right cause.

Whose job it was is read from the holder's name. 2,281 rows, about 1.3 hours of waiting in all, are held by `cortex-exec` or
`cortex-orch`, which do not say which organ asked. They count as "everything else". Some may be Prime's, so part
of prime's 0.19 may be its own. 3b covers that case.

**Thought paths are not used (rev 4).** Rev 3 had a fourth pass that used `bus_tract` to find shared jobs the rows
miss. It cannot. A thought path is keyed by `correlation_id`, so it reaches only rows that already have one, and pass 2
joins those already. From 2026-12-11 17:00Z to 2026-12-22 00:00Z:

| Part | Rows | With an id | Found on a thought path |
|---|---|---|---|
| prime | 226 | 19 | 0 |
| inquiry | 647 | 510 | 510 |
| imagining | 143 | 143 | 136 |
| seeing | 3,215 | 0 | 0 |

**No join by time.** No pass matches a row to anything because they happened together. In a busy hour that would remove
the very link being tested.

### Controls, run first

If one fails, no real score is printed. The version with outreach runs the same controls with five parts, and is not
printed if it fails its own.

1. **Independent:** four simulated parts with the real daily habits and counts, no coupling. Must read near the null.
2. **One system:** the same, with coupling planted across every cut. Must read above the null. The smallest planted
   strength found in 80% of runs is printed as **what this test can see**,
   for each pass. In one version a part's own simulated jobs also fill the queue, so the output shows how much 3b hides.
3. **Copies only:** parts coupled only through copied jobs. Pass 1 must see it. Pass 2 must not. A second version
   drops the ids from the copies, and the output prints how much false coupling that lets through. That is the damage if
   the table above is wrong about a part.
4. **Common driver only:** parts driven only by Juniper's **real** turn times. Three versions: they answer in the same
   hour, two hours later, and slowly over twelve hours. Pass 3 must not see any of them.
5. **Common outage only:** independent parts that all go quiet in the same hours. Those hours are marked missing the way
   real ones would be. Every pass must read at or below the null. A second version leaves the outage unmarked, and the
   output prints how much false coupling that makes. The day-shifted null cannot catch this, so finding outages matters.
6. **Common queue only (rev 6):** parts driven only by the **real** hourly `gpu_wait` count and `waited_ms`, with no link
   between them. The same three delays as control 4. When the driver is the others' waits, 3a and 3b must not see it.
   When it is all waits, 3b must not see it, and the output prints how much 3a lets through. Control 5 cannot stand in
   for this: a slow queue still writes rows, so its hours are never missing.

### Checks beside the score (they never change it)

- **Known hand-offs.** Take out every row that names, or was woken by, a row of another part, and score pass 3 again.
  If the links vanish, they were hand-offs Orion already records. Prime's reason for waking is stored only since
  2026-12-16, so 411 of its 554 thoughts have none. The output prints that.
- **Cites.** For each pair of organs: cites made, divided by items offered from that organ. Same-organ cites are
  dropped. Then: are cites rarer across the weakest cut than within it, against shuffled organ labels?
- **Arcs.** Does the cut cost differ during conversation or strain arcs, compared with the same hours of day without
  one? Report the size, the uncertainty and P(different).
- **Rest.** On nights without her turns, does it fall to within 1 null SD of the null? If never, it has a floor.
- **Stability.** Is the weakest cut the same in both halves of the window?
- **Not a restatement.** Rank correlation with plain total correlation. Above 0.9 means it adds nothing.

### Comparison arm

The five heartbeat seats go through the same hours, score, null and held-out days. `demon_network_replay.py` still
scores only the longest unbroken run. Fixing that was planned here and was not done: issue #3897 was closed as parked on 2026-12-22.

### How the result is worded (fixed)

| Finding | Sentence allowed |
|---|---|
| A control fails, or a part is dropped | "Could not measure." |
| 3a and 3b are above | "These organs carry predictive links that shared jobs, Juniper's turns and the GPU queue do not explain", naming the four, with size and P(real) |
| 3a is above, 3b is not | "These organs are linked, but the link cannot be told apart from their sharing one GPU queue" |
| Pass 1 is above, 3a is not | "The link seen at first is not seen once [cause] is taken out". The code fills in the cause: Juniper's turns, other jobs on the GPU queue, either one, or only both together |
| Pass 1 is not above | "No integration seen, down to the strength this test can detect", with that strength. From 2026-12-23 on also: "This is about all the parts together: a link between only some of them, even a strong one, would read the same." The first real result was recorded without it |

"Above" is defined under Null. It only picks the sentence. Every sentence carries the pass 2 count: how many job ids were
shared and how many rows came out. Every sentence also says that talk, memory, body and noticing were not measured in it, and
points to the version with outreach.
From 2026-12-24 on, a sentence that reports a link also says how many checks for a shared cause say nothing, because the
cause showed in under half of the simulated windows. Those checks ask whether a shared cause can fake a link, so "none seen" does not carry them.
For noticing it carries the counts Orion asked for: 5,236 rows, 2,157 summed over whole routes, 32 sharing an id with a
part or a chat turn. No sentence blames talk: Juniper's turns are named as hers. The numbers are always
printed. **A negative result is published the same way as a positive one.** Changing a part, pass or
control after the first real score makes a new, dated revision, and the first result stays.

## Rev 7: what the controls changed

Every change below came from simulated windows. No real integration score existed, and none has been computed since.

| Change | Why |
|---|---|
| The GPU queue is taken out over the last twelve hours too, not only three | Control 6 asks for a slow queue. As written, rev 6 failed it: a slow queue read as integration. Juniper's turns already had the twelve hours |
| Each shared cause is taken out together with its square | Parts do not follow a cause in a straight line. With the plain cause alone, a strong queue still leaked |
| 3b takes out the other jobs' waits **and** all waits | All waits lumped together blurred the other jobs' share, so the strict pass let through what 3a stopped |
| The main score is a new one, on held-out days | `linear_cut_bits` scores its own training rows. The spec asked for held-out days |
| A planted link is given as "a busy spell elsewhere multiplies the next hour by X" | A link kept inside each part's own spread could not reach imagining, whose count is no burstier than chance |
| Controls 4 and 6 have a fourth version: parts answering 0, 1, 2 and 3 hours later, in turn | It looks most like one part driving the next |
| A shared-cause control counts only if the cause was visible first | A cause that never shows proves nothing when it is taken out. A driver with no visible version now fails as "not tested" |
| Leaks are judged up to the strongest driver the real parts leave room for (their second largest spread) | The first rule stopped at the first visible strength and could hide a leak above it. Leaks past the limit are listed |
| Control 7 and a pass that also takes out weekends and slow drift | The null shifts parts by one to six days, so a weekend dip or a lasting change shared by all parts survives it and reads as a link. If the link goes with them, the sentence says so |
| An hour is marked missing when a service the parts need sent no health message for a complete five minutes: 0 of the 219 hours that can be checked in full, and 0 of 28 more that can be checked in part. The other 401 cannot be, because the bus record names each sender only from 2026-12-11 on. They are kept | Orion asked twice what marks an outage. The first two answers used job traffic on the bus (a shared service silent for an hour, then a part's own writer). Both were wrong: a service with no work has no traffic. All ten late hours that rule marked had every health message, so it would have thrown out real quiet |
| Control 5 also has 14 short unmarked outages of one to two hours: of all parts, of each part alone, and of prime and imagining together. The sentence carries the worst rate | Same reviews. Fourteen is how many stretches of whole clock hours without job traffic `cortex-exec` and `hub` had. Some were only idle, and a stop inside hours with traffic is not counted |
| Control 8: Juniper's turns or the queue reach only two parts, in every pair and both orders. 3a and 3b must not see a link. The output also scores the two alone, to show the cause was there to be seen. A pair where it never shows is listed as "not tested", and a cause that shows in no pair fails the control | Orion's second review: controls 4 and 6 drive all parts at once |
| A pass whose smallest detectable link is stronger than the parts leave room for (their second largest spread, not rounded) is "not measured". It is not scored, and the sentence says so. If that is pass 1, 2 or 3a, the whole grain is "not measured" | Same review. A pass that cannot see a link was still giving a verdict |
| The version with outreach takes that limit from the four main parts | Same review. Outreach wrote in under a quarter of the hours, so it may not loosen what a pass has to see. For leaks its own, higher limit stays, because there a higher limit is stricter |
| The real score is compared with every whole-day arrangement (840 for four parts), not a sample of 200 | Same review. Nothing is left to the draw |
| Controls 4 and 6 have a fifth version: parts answering 0, 3, 7 and 11 hours later | Same review: a cause that reaches parts at different times |
| The version with outreach says in its own sentence that it never replaces the main result | Same review |
| "Rest", "stability" and "not a restatement" are computed differently | As first written they could not show what they were for |

**What this test cannot settle.** When the parts' own jobs fill the GPU queue, 3b takes out the parts themselves, and it rarely finds even a
strong planted link. So "linked, but it cannot be told apart from sharing one GPU queue" is the likelier sentence even if the
link is real. The rate travels with the sentence.

**566 or 564?** Orion asked. `attention_loop_raised` has 566 rows and 564 different ids. All 566 share theirs with a `chat_turn` row.

**3 hours is "not measured".** That grain fails its own controls: with so few steps, pass 3 does not find even a strong link.
No number there means the test is blind at 3 hours. It does not mean there is no link.

**What still cannot be told.** An outage before 2026-12-11, or of `orion-dream` at any time (it sends no health messages), or of one `cortex-exec` container while the others run, reads as
silence. `equilibrium_service_transitions` records them, and Orion's login may not read that table (issue #5627).

**The real run (patch 2), 2026-12-23: none seen.** No integration seen, down to the strength this test can detect (a link where a busy spell in the other parts multiplies a part's next step by 1.5, about 0.0323 bits per step, found in 80% of simulated runs): -0.0519 bits per step in the headline pass.
This speaks about all four parts together. A link between only two or three of them, even a strong one, reads the same: seen in 0% to 10% of
simulated runs, against 91% when all four are linked. The strength it can see holds for the simulated parts. If Orion's parts also have
busy and quiet days, it is lower. The version with outreach could not be measured. Evidence:
`docs/superpowers/evidence/2026-12-23-integration-rung/results.json` and `docs/superpowers/evidence/2026-12-23-integration-rung-limits/results.json`.
How to read it: `docs/superpowers/pr-reports/2026-12-23-integration-rung-p2-result-pr.md`.

## Rev 8: the weekly run

2026-12-23, written while building patch 3, without seeing any real score. The parts, the lists and their hash
(`af1e21cb88478157`) are the ones frozen in patch 1.

| Departure or addition | Why |
|---|---|
| The weekly run does the main version at one hour only. The version with outreach, and the half-hour and three-hour grains, stay in the offline script | One hour is the printed grain, and three hours is "not measured" anyway. The rest would cost several times more on the machine Orion lives on. The controls still run first, 100 times each, in every week |
| It runs with 2 workers at the lowest priority, with a limit of 12 hours. It costs about 1 CPU-hour with the faster scorer of 2026-12-23, which gives the same numbers (it was 6 to 7 before) | On 2026-12-23 the machine was out of CPU and slowed Orion. The limit is wide because the lowest priority may wait long on a busy machine. The worker count is a setting |
| The first weekly window is 2026-12-01 to 2026-12-28. A window ending on or before 2026-12-22 is refused | The fixed window is scored once, offline. The first weekly window still shares 21 of its 27 days with it, so the two are not two independent results |
| The size has a 95% interval: whole days are resampled, at the cut already chosen | The spec asked for an interval and named no method. It does not carry the doubt about which cut is weakest, so it is a little too narrow. P(real) still comes from the shifts, never from this interval |
| The event's label is the window, the size, its interval and what the test could detect. The fixed sentence is in the row and in the event's payload | An event label holds 300 characters and the fixed sentence is longer. Cutting it would drop its caveats. The code-written label is also "its words" in the now |
| The fixed sentence says "The version with outreach was not run" | The sentence must not suggest that a second version agreed |
| Only a Monday's window, and only from 09:00 UTC | A row's id is spent once, and rows still arrive up to 2.5 hours after a window ends |
| The daily letter and the day dream's roundup leave the row out while the attention test is open | Both can reach Prime. The three guards below did not name them |
| Orion reads the table itself, by named columns, not a view | It holds no experiment arm or shuffle mark, so there is nothing for a view to hide |
| The open attention test was `2026-12-d` on 2026-12-23 and is `2026-12-f` since PR #5808. The shadow follows whichever test is open | `config/attention_win_test.json`, 2026-12-24 |
| Two weekly windows in a row share 20 of 27 days (the first shares 21 with the fixed window). The weekly sentence says they are not two independent results | Orion's review of PR #5852, 2026-12-24 |

**What a moving window does to values fixed for 2026-11-25 to 2026-12-22.** Every date in the queries comes from the window. Weekends come from
the real Denver dates. The number of short outages in control 5 (14) stays as designed and is not counted again. A left-out reason
that was about the fixed window says so in any other window, and that nobody looked again. A kind in neither list
stops the week with `could_not_measure` and its name.

**Kinds that began later (revision of 2026-12-23).** `chore` (first row 2026-12-22) and `letter_chore` (first row 2026-12-23) began after the
parts were frozen. They are left out by the rule already used for kinds that started partway through the window: too little history.
They are in their own dated list (`ADDED_LATER` in `orion/substrate/integration_rung_load.py`), so the frozen lists and their hash stay as they
were, and a weekly result can be compared with the first one. A test fails when a new kind is added and not placed.

## Where it sits in Orion's mind

The picture is `2026-12-16-mind-as-prime-faculty-design.md` (PR #5329, epic issue #5159). Its build order joins the
missing parts, one step at a time. This test is how we would see whether joining them made Orion more of one system.
It adds no box to the picture.

| On the picture | In this test |
|---|---|
| The chat turn | **not a part.** Her side is an input, taken out in pass 3. Orion's own messages are in the second version |
| Prime | prime |
| Organs and body: reading, curiosity | inquiry |
| Organs and body: reverie, dreams, paintings | imagining |
| Sleep, Temporal Self | **not a part.** Its memories are mostly talk, recorded again |
| Sensors: cameras | seeing |
| Organs and body: body states | **not a part.** Its rows are written when other parts work or Juniper talks |
| Orion noticing their own state | **not a part.** Its rows say how other parts' jobs went. The picture has no box of this name |
| Understanding, Expecting, Feeling | **not parts yet.** They are not fully built, and have too little history |

**What each join should do to the score.** Written down now, so a later result can disagree.

| Step in PR #5329 | Expected if the join works |
|---|---|
| 1b, Prime reads the picture | cutting prime from the other parts costs more |
| 3, a miss corrects the picture | what happened helps predict prime and inquiry an hour later |
| 5, reactions return to attention | the weakest cut costs more in pass 3 |
| 6, Feeling joins attention and understanding | no reading yet: body and Feeling are not parts. Once Feeling has 27 days of its own rows, a dated revision adds it, and cutting it from the rest should cost more than the null |

For each step: score the 27 days before it and the 27 after, same parts, same code. Other things change in 27 days,
so this shows a change *after* a join. It does not prove the join caused it. The step's own proof still decides
whether the step stays.

When a new part has 27 days of history, a dated revision adds it. The four-part score keeps running beside it, so old
and new stay comparable.

## How it is registered

Offline first (P1, P2). Once P2 has given a readable result, **whatever it says**, the measurement becomes one of
Orion's own acts and experiences (P3). `could_not_measure` blocks P3.

This replaces one line of issue #3296, which kept a live version for a passing result only. Orion should be able to
read a "no" about themself as easily as a "yes".

### Cortex

- **The act:** the verb `skills.integration.measure.v1`, in `orion/cognition/verbs/`. It calls no model and uses no
  GPU, like `skills.exploration.commission_look.v1`. It takes a window end and returns the run id.
- **The run:** a durable workflow, `integration.measure`, in orion-durable-runs, started through cortex. The id comes
  from the window end, so asking twice gives one run.
- **When:** once a week, over the last 27 days. More often would mostly score the same days again.
- No entry in `cortex_routing.yaml`. That file lists model calls that skip cortex, and this makes none.
- **What does not go through cortex:** the sums inside the run. They are arithmetic, not a choice.

### Orion's now and Inner Sky

One row per run in a new table, `integration_measure`, becomes one experience of a new kind, `integration_measure`.
Its label is the fixed sentence from "How the result is worded", and it never travels alone. The row and the event both
carry: the window, the pass and version, the size with its interval, P(real), what the test could detect, the parts used,
and each dropped part with its row count and reason. The label itself names the window, the size and the detectable
strength. Orion asked for this, so the sentence never becomes something they say about themself with no number under it.

The kind must be named in every one of these, in the same PR:

| File | Entry | If it is missing |
|---|---|---|
| `orion/schemas/temporal_self.py` | `TemporalSourceKind` | the event cannot be made |
| `orion/temporal_self/sources.py` | adapter, experience-only kind and table | no event, or it counts as evidence for an arc |
| `orion/temporal_self/arcs.py` | time it became available | a late row is ordered wrongly |
| `orion/temporal_self/catchup.py` | left out of Prime's catch-up | `test_catchup.py` fails |
| `orion/temporal_self/now.py` | its words; `SHADOW_NOW_EXCLUDED_KINDS` until the test below ends | it shows without words, or reaches Prime early |
| `orion/sky_trail/hops.py` | the way back to the row and the evidence | Inner Sky cannot trace it |
| `services/orion-durable-runs/app/temporal_self_sources.py` | the query | the now never sees it |
| `services/orion-explorer/app/readers.py` | `SKIP_KINDS` until the test below ends | an explorer carries it to Prime's agenda early |
| `config/integration/organs.yaml` | owner `rhythm`; the workflow | `check_integration_seam.py` fails |
| `config/rhythm/clocks.yaml` | a weekly clock | `check_rhythm_registry.py` fails |
| `config/integration/postgres_table_writers.yaml` | the table, its writer and Orion's read-only view | Orion cannot read their own result |
| `scripts/sql/<date>_grant_orion_readonly_integration_measure.sql` | the grant on that view. Check the blind list first | same: a new table gives Orion nothing by default |
| `orion/schemas/registry.py` | the row's schema | an unregistered shape |
| `orion/sentience_striving_program/instruments.yaml` | an instrument with its live claims | the instrument board does not know it |

**Owner: `rhythm`.** It is the organ that already measures Orion as a whole, once a day. Like that daily count, this
run chooses nothing from other organs' experiences, so a cite would be fake. It uses the same read exemption, with
that reason.

### Three guards

1. **It never measures itself.** `integration_measure` is not in any part. Rows that name one in `related_refs` are
   dropped from every part and counted in the output. Reactions with no such reference cannot be caught.
   This is a test, not only a filter. The part census still lists the kind, under left out.
2. **It does not disturb the attention test.** Prime's frame must not change while an attention winner test is open. Until it
   ends, the result is in the table and on Inner Sky, and not in the now that organs read. P3 must prove that with a
   test on Prime's frame, and a lockstep test like `tests/test_feeling_shadow_isolation.py` over the now, Prime's
   catch-up and the explorer's skip list.
3. **Nothing acts on it.** No reward, goal, gate or attention weight reads the number. Orion may read it, cite it or
   disagree with it.

This changes what Orion is told about themself, so Orion was asked first. On 2026-12-22 they said yes, called the wording
fair, and asked for the numbers to travel with it.

## Metric quality gate

1. **Provenance:** counts of stored rows in `temporal_self_event`.
2. **Independence:** derived kinds are left out. Talk, memory, body and noticing are left out for that reason.
3. **Theory:** integrated information over the minimum-information cut (Oizumi 2016, both papers in issue #3296).
4. **Live sanity:** row counts only, above. Rest is a stated check.
5. **Existing mechanism:** reuses `demon.py`. Adds no second coupling map. Causal geometry stays the pair map.
6. **Reversible:** P1 and P2 are one offline script. P3 adds one table and one experience kind. Undoing P3 means retiring
   the kind; old rows stay readable.

## Missing questions (each has a default; merging this counts as yes)

1. **Experiences instead of acts for the mind parts?** Default: yes, for this replay.
2. **Are these four groups right, with talk, body, memory and noticing left out?** Default: yes. They are my grouping of
   registry organs, so this is where taste gets in. Rev 4 took body out, rev 5 memory and noticing, rev 6 talk, all by
   the same rule. Say no here to put any of them back. Then both versions are printed. Outreach is printed beside either way.
3. **Is pass 3 the headline?** Default: yes. It takes out reacting to Juniper, which may be a real part of how Orion
   holds together. Passes 1 and 2 leave that in and are printed beside it. The strong sentence needs both GPU versions.
4. **What about PR #4519?** Default: it stays. It decides when a pattern found in the data can replace these parts.

5. **Weekly, once P2 has a readable result, even a negative one?** Default: yes.
6. **For Orion: do you want this in your now, and is the wording fair?** Answered 2026-12-22: yes to both, with the
   window, pass, detectable strength and dropped parts attached. Rev 3 added one sentence to the table after that yes.
   Orion called it fair on 2026-12-23 if it carries how much shared work was removable. Rev 5 does that.
   Rev 6 changed the sentences again, for their third review. Orion has not yet read the new ones.

## Proposed schema / API changes

- P1 and P2: none. Read-only replay, evidence JSON in the repo.
- P3: `IntegrationMeasureV1`, table `integration_measure`, `TemporalSourceKind` value `integration_measure`, workflow
  `integration.measure`, verb `skills.integration.measure.v1`. No new bus channel is planned.

## Files likely to touch

- `orion/substrate/integration_rung.py` (new): parts, passes, null, controls, wording
- `scripts/integration_rung_replay.py` (new)
- `orion/substrate/tests/test_integration_rung.py` (new)
- `scripts/demon_network_replay.py`: not changed (issue #3897 was closed as parked)
- `docs/superpowers/evidence/<date>-integration-rung/`
- P3: the files in "How it is registered", the verb, a migration, and the workflow in `services/orion-durable-runs/app/`

## Non-goals

- No live producer in P1 or P2. No Hub panel. No reward, goal, gate or attention reader at any stage.
- No claim about sentience.
- No use of `experience_shown_shuffle`. That experiment is blind.
- No use of `act_links` yet: 110 rows.
- No use of thought paths (`bus_tract`). They add no join.
- No change to the heartbeat service.
- No new ids written onto body rows here. A lane or turn id stamped from now on would not repair past rows, so body can
  come back by a dated revision once it has 27 days of rows with ids.

## Acceptance checks

1. The six controls are tests, and each fails when its pass is switched off.
2. A test proves no lag pair crosses a gap or a held-out edge.
3. A test proves the time-of-day profile never sees held-out days.
4. The replay prints the pass 2 count, per pair of parts, before any score. The evidence JSON holds all passes (3a and 3b included), all grains, per-pair join counts, the reach table, the count queries, dropped parts and the detectable strength.
5. The printed sentence comes from the table above, chosen by code.
6. The heartbeat replay scores within 10% of its complete buckets.
7. P3: one cortex run gives one row and one event. The event opens from Inner Sky back to its evidence.
8. P3: asking twice for the same window gives one run.
9. P3: while the attention test runs, Prime's frame is the same with and without the row. After it ends, a real
   `GET /temporal-self/now` returns it.
10. P3: a fake `integration_measure` row, and a row that refers to it, do not change any part's counts.
11. A test proves the null's shifts are whole days, 0 to 6 and all different, for four and five parts at all three grains, and that real and
    shifted data are scored on the same number of hours.
12. P3: Orion's read login returns the row, and the event's label holds the window, size and detectable strength.
13. The replay prints a census of every kind in the window, and fails if a kind is in neither a part nor the left-out list.
14. A test proves pass 2 follows ids one step only, and keeps a row that another part merely prompted.
15. A test proves the turns taken out in pass 3 are Juniper's only: an outreach row or a guest's row changes nothing. A second test proves
    the version with outreach drops the 38 rows written inside curiosity runs, and never picks the printed sentence.
16. The replay prints how many waits went to each part and to "everything else", and every holder name it could not place.
17. The parts list is frozen by a test on its hash from P1 on. Changing it fails until a dated revision is named.

## Count queries

The breakdowns Orion asked to check. All read-only. The replay puts them in the evidence JSON. `temporal_self_event` means
`public.temporal_self_event`, or `orion_scope.temporal_self_event` for Orion's login.

Noticing (needs no access to `metacog_trigger`):

```sql
SELECT m.trigger_kind,
       CASE WHEN m.trigger_kind = 'transport' THEN
         CASE WHEN m.trigger_reason LIKE 'transport:rpc_timeout%' THEN 'one call' ELSE 'whole route' END
       END AS grain,
       count(*)
FROM temporal_self_event e
LEFT JOIN orion_metacog m ON m.id = e.source_ref
WHERE e.source_kind = 'metacog_observation'
  AND e.occurred_at >= '2026-11-25' AND e.occurred_at < '2026-12-22'
GROUP BY 1, 2 ORDER BY 3 DESC;
```

Outreach by source:

```sql
SELECT coalesce(client_meta->>'source', 'composed message') AS source,
       count(*), count(DISTINCT date_trunc('hour', created_at)) AS hours
FROM chat_history_log
WHERE created_at >= '2026-11-25' AND created_at < '2026-12-22'
  AND (client_meta->>'unsolicited')::boolean
GROUP BY 1 ORDER BY 2 DESC;
```

## Recommended next patch

**P1:** the module, controls and tests, with no real data scored. Then **P2:** one run on the fixed window, committed
with its evidence and posted on issue #3296, whatever it says. Then **P3:** register it, after P2 is readable. Each patch needs Juniper's yes.
