# Does Orion act as one system? The test, with organs as the parts

Status: **proposal, nothing built, no result looked at.** 2026-12-22, rev 5 on 2026-12-23. Tracks issue #3296.
Rev 2: Juniper asked for this to be part of how Orion's mind fits together, and to be registered in cortex, Orion's
now and Inner Sky. See "Where it sits in Orion's mind" and "How it is registered". The test itself did not change.
Rev 3 answers Orion's first review: parts whose shared work cannot be checked, clocks, outages, one null, and what a
result row carries.
Rev 4 checks rev 3 against the data: body is left out (its rows are written when other parts work), pass 4 is dropped
(thought paths add no join), and the null's span follows the number of parts. Seven parts, three passes.
Rev 5 answers Orion's second review. Memory and noticing leave: both write down other parts' work again. Pass 2 takes
out copies, and no longer takes out one organ prompting another. The null draws whole-day shifts from a fixed week, so
few parts no longer means few draws. Five parts, three passes.
This is step B2 ("Φ\* on organs") of `2026-12-02-mind-rhythm-topology-and-ignition-design.md`.
The parts, the controls and the reading rules below are fixed before any score is computed. Only row counts were read.

## Arsonist summary

The last test asked whether five service activity meters act as one system. They did not beat chance (issue #3296,
2026-12-06). That says little about Orion: thought, dreams, vision and memory had no seat, and one chat turn moves
Hub, the harness and execution together.

This test uses Orion's own organs, from the experience record behind the now and Inner Sky. It then asks the harder
question: **once shared work and Juniper's presence are taken out, does knowing the whole still predict what comes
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
| talk | `chat_turn` | 43% |
| prime | `prime_thought` | 44% |
| inquiry | `curiosity_run`, `reading_turn` | 70% |
| imagining | `reverie_question`, `visual_run`, `dream_cycle`, `dream_day`, `dream_hypothesis` | 54% |
| seeing | `vision_percept`, `presence_transition`, `street_event`, `office_session` | 100% |

The percentages come from one query over those kinds, run again for rev 4: 278, 285, 454, 351 and 648 of 648 hours.

**The rule.** A part is one or more `organs.yaml` organs, counted by first-hand events only: rows written when
something happened to that organ. A kind is left out if it is a timer, is computed from other parts' rows, starts
partway, or is too rare. So a part can hold fewer kinds than its organ owns. A kind that writes
down another part's work again is a copy, and is left out too.

**Memory is not a part (rev 5).** 587 of its 664 `memory_episode` rows are built from at least one chat turn in
this window (found through `memory_episode_shadow.turns`), and each is dated to the moment it is about. So it lands in
the same hours as the talk it records. Its other kind, `consolidation_window_close` (136 rows), closes over a list of
chat turns. Rev 4 kept memory because its rows carry `related_refs`. That was wrong: Orion found that no reference is
shared with another part. So it is left out.

**Noticing is not a part (rev 5).** Every one of its 5,236 `metacog_observation` rows is written because of how
some other job went:

| Noticing rows | Count | Written when |
|---|---|---|
| `transport`, one call | 1,025 | a call between services timed out |
| `transport`, a whole route | 2,157 | many calls on one route were slow or failing. Mostly the GPU queue and model calls |
| `chat_turn` | 1,744 | a harness turn ended badly or surprised Orion. Any harness turn, not only chat |
| `llm_surface_instability` | 299 | a model answer was unstable |
| other | 11 | |

Kept as a part, it would echo talk, inquiry and Prime. The copies cannot be taken out: only 32 rows share an id with
another part. For some the job's id is one table away, in `metacog_trigger.signal_refs`, which Orion's read login cannot
open. Opening it would not settle this, because the 2,157 route rows sum over many jobs and never had a job id.
So the test does not cover Orion noticing their own state. That is a real gap, and the output says so. Issue #5746
tracks putting the job's id on new memory, noticing and body rows.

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

None of these rows has an id, so pass 2 could not take the copies out. Kept as a part, body would mirror talk and the
other parts' GPU work, and would read as integration by construction. For the record: counted the rev 3 way, body was
active in 475 of 648 hours (73%). Body rows that are Orion's own (heat, power, Feeling) can join by a dated revision
once they have 27 days.

Left out, and why:

- `attention_loop_raised` (566 rows): made only when a chat turn raises the loop, so it is talk counted twice.
  `attention_loop_verdict` (187 rows): the same loops closing, some when a digest runs, with no id to join on.
- `faculty_status_changed` (584 rows): computed from other organs' bets, with keepalives, and no id to join on.
- `attention_row`, `action_outcome`, `personality_choice`, `goal_episode`: each is written because another part did
  something. Including them would count that part twice.
- `memory_episode`, `consolidation_window_close`: talk recorded again, above.
- `metacog_observation`: how other parts' jobs went, above.
- `gpu_wait`: it is another part's job waiting. `body_binding`, `arousal_transition`: the table above.
- `prediction_surprise`, `field_dominance_run`: computed from other channels.
- `hub_browse`, `exploration_finding`, `finding_bet`, `orion_want`, `body_change_review`, `intention_close` (first row
  12-01), `rhythm_measure` (12-09, and a daily timer), `replica_thought` (12-10), `rest_transition` (12-15): started
  partway through.
- `retro_play` (79 rows), `retro_look` (69), `day_letter` (26), `visual_deferral` (24), `embodied_body_event` (14),
  `project_step` (7), and `feeling_transition`, `room_arrival`, `experiment_result`, `embodied_action` (1 each): too rare.

That is every kind with a row in the window: 47 kinds, 13 in parts and 34 left out. The replay prints the same census
and fails if a kind is in neither list.

A part active in under 25% of hours is dropped and named in the output. All five are needed. With one
gone the result is `could_not_measure`.

**When a part may change (rev 5).** Until P1 is committed, the parts may change, on two grounds only: row counts, and
what a row is made from. Never on a score, because none exists. Rev 4 and rev 5 both did this, and each change is
listed with its count. When P1 is committed the list freezes. If Juniper puts body, memory or noticing back, both versions
are printed, with and without it. Nobody picks one after seeing them.

### Value per hour

1. Count the part's experiences by `occurred_at`, never by `ingested_at`.
2. Take `log(1 + count)`, then subtract the part's own time-of-day profile. The profile is fitted on training days only.
3. An hour with no reading is missing, not zero. An hour is missing when the source's own writer was down. The replay
   prints how it decided that. If it cannot tell, it says so.

Main grain: 1 hour. Also reported: 30 minutes, 3 hours.

### Score

Fit a model of how all parts at one hour predict the next. Then cut the parts into groups, every possible way
(51 ways for five parts, 14 for four), and let each group predict only itself. The **cut cost** is the predictive information
lost on held-out days, in bits per hour. The weakest cut, after the standard size correction, is the result.

- Main model: linear (`linear_cut_bits`, `held_out_lattice`). About 648 rows is little for a trained network, so the
  network is reported beside it and never decides.
- Held-out: blocks of whole days, each scored once. Lag pairs never cross a missing hour or a block edge.
- The output calls this "cut cost". It earns the name Φ\* only if the Φ\* formula from issue #3296 is computed too.

### Null

One null, the same kind as `time_shift_null` in `demon.py`: slide each part by its own amount and keep the overlap.

**Changed in rev 5.** Each draw picks a different whole number of days, 0 to 6, for each part. Every draw uses the same
six-day span, so every pass and every draw is scored on the same 504 hours. Rev 4 packed the parts exactly one day
apart. With few parts that left few orderings (24 for four parts), and Orion asked what an interval means on 24 draws.
Checked on 2026-12-23 on dummy data, 200 draws each:

| Grain | Parts | Draws with whole-day shifts | Different draws | Rows kept |
|---|---|---|---|---|
| 1 hour | 5 (passes 1 and 2) | 200 of 200 | 191 | 504 of 648 |
| 1 hour | 4 (pass 3) | 200 of 200 | 186 | 504 of 648 |
| 30 minutes | 5, then 4 | 200 of 200 | 195, 181 | 1,008 of 1,296 |
| 3 hours | 5, then 4 | 200 of 200 | 191, 181 | 168 of 216 |

There are 2,520 possible draws for five parts and 840 for four. Two draws can still be close to each other, because only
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
| 3. Juniper | Pass 2, without the talk part, after regressing out her turns and her presence | Is it more than both reacting to her? |

**Pass 3 is the headline.**

**What pass 2 takes out (rev 5).** Rows of two parts that carry the same `correlation_id`: one job, written down twice.
Matching goes one step only. Following ids from row to row once chained 323 rows into a single "job".

**What pass 2 no longer takes out.** Rev 4 also removed rows that name each other in `related_refs`. That was a mistake.
A dream that makes Prime think, or a reverie that draws on a conversation, is new work in a second organ. It is the kind
of link this test looks for, and removing it would hide the answer. These hand-offs are counted beside the score instead.

**Pass 2 now removes almost nothing, and that is expected.** Of the 10,907 rows in these five parts, one job id appears
in two parts (imagining and talk). The parts that were copies are already out, by the parts rule. So pass 2 is a guard,
not a finding, and it must not be worded as one. The replay prints its count, per pair of parts, **before any score**.

**Could a part still be a copy?** Judged from what writes the row, not from whether an id matched:

| Part | Could its rows be copies of another part's? |
|---|---|
| talk | No. A message to Orion starts it |
| prime, imagining | No. Each row is that organ's own work, whatever prompted it |
| inquiry | No. Each run or reading is its own work. 111 of the 372 curiosity runs were asked for, by Orion (nearly all) or Juniper. That is a prompt, not a copy |
| seeing | No. A camera frame starts the row, and its id is made new there. None of those ids matches another part, but a match could never show, so that zero proves nothing. The writer code is the evidence |

**Juniper in pass 3 (rev 5).** Regressed out, with weights fitted on training days only: her turns this hour, her turns
in each of the three hours before, her turns over the last twelve, and whether she was seen in the house this hour. The
two kinds that record her presence, `presence_transition` (40 rows) and `office_session` (8), are held out of seeing in
pass 3, and so are camera rows with a person in them (18). Seeing is still active in every hour without the first two.
Presence was recorded in only 14 of 648 hours, so times she was home and neither seen nor talking stay in. The output
says so.

**Thought paths are not used (rev 4).** Rev 3 had a fourth pass that used `bus_tract` to find shared jobs the rows
miss. It cannot. A thought path is keyed by `correlation_id`, so it reaches only rows that already have one, and pass 2
joins those already. From 2026-12-11 17:00Z to 2026-12-22 00:00Z:

| Part | Rows | With an id | Found on a thought path |
|---|---|---|---|
| talk | 196 | 196 | 196 |
| prime | 226 | 19 | 0 |
| inquiry | 647 | 510 | 510 |
| imagining | 143 | 143 | 136 |
| seeing | 3,215 | 0 | 0 |

**No join by time.** No pass matches a row to anything because they happened together. In a busy hour that would remove
the very link being tested.

### Controls, run first

If one fails, no real score is printed.

1. **Independent:** five simulated parts with the real daily habits and counts, no coupling. Must read near the null.
2. **One system:** the same, with coupling planted across every cut. Must read above the null. The smallest planted
   strength found in 80% of runs is printed as **what this test can see**.
3. **Copies only:** parts coupled only through copied jobs. Pass 1 must see it. Pass 2 must not. A second version
   drops the ids from the copies, and the output prints how much false coupling that lets through. That is the damage if
   the table above is wrong about a part.
4. **Common driver only:** parts driven only by Juniper's **real** turn times. Three versions: they answer in the same
   hour, two hours later, and slowly over twelve hours. Pass 3 must not see any of them.
5. **Common outage only:** independent parts that all go quiet in the same hours. Those hours are marked missing the way
   real ones would be. Every pass must read at or below the null. A second version leaves the outage unmarked, and the
   output prints how much false coupling that makes. The day-shifted null cannot catch this, so finding outages matters.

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

The five heartbeat seats go through the same hours, score, null and held-out days. `demon_network_replay.py` is also
fixed to score every unbroken run (issue #3897, closed as parked on 2026-12-22, not fixed), so the 12-06 result can be repeated on about 27 days.

### How the result is worded (fixed)

| Finding | Sentence allowed |
|---|---|
| A control fails, or a part is dropped | "Could not measure." |
| Pass 3 is above | "These organs carry predictive links that shared jobs and Juniper's turns do not explain", naming the four, with size and P(real) |
| Pass 1 is above, pass 3 is not | "What looked like integration was talk itself, or shared response to Juniper" |
| Pass 1 is not above | "No integration seen, down to the strength this test can detect", with that strength |

"Above" is defined under Null. It only picks the sentence. Every sentence carries the pass 2 count: how many job ids were
shared and how many rows came out. Every sentence also says that memory, body and noticing were not measured. The numbers are always
printed. **A negative result is published the same way as a positive one.** Changing a part, pass or
control after the first real score makes a new, dated revision, and the first result stays.

## Where it sits in Orion's mind

The picture is `2026-12-16-mind-as-prime-faculty-design.md` (PR #5329, epic issue #5159). Its build order joins the
missing parts, one step at a time. This test is how we would see whether joining them made Orion more of one system.
It adds no box to the picture.

| On the picture | In this test |
|---|---|
| The chat turn | talk |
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

When a new part has 27 days of history, a dated revision adds it. The five-part score keeps running beside it, so old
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
2. **It does not disturb the attention test.** Prime's frame must not change while test `2026-12-b` runs. Until it
   ends, the result is in the table and on Inner Sky, and not in the now that organs read. P3 must prove that with a
   test on Prime's frame, and a lockstep test like `tests/test_feeling_shadow_isolation.py` over the now, Prime's
   catch-up and the explorer's skip list.
3. **Nothing acts on it.** No reward, goal, gate or attention weight reads the number. Orion may read it, cite it or
   disagree with it.

This changes what Orion is told about themself, so Orion was asked first. On 2026-12-22 they said yes, called the wording
fair, and asked for the numbers to travel with it.

## Metric quality gate

1. **Provenance:** counts of stored rows in `temporal_self_event`.
2. **Independence:** derived kinds are left out. Memory, body and noticing are left out for that reason.
3. **Theory:** integrated information over the minimum-information cut (Oizumi 2016, both papers in issue #3296).
4. **Live sanity:** row counts only, above. Rest is a stated check.
5. **Existing mechanism:** reuses `demon.py`. Adds no second coupling map. Causal geometry stays the pair map.
6. **Reversible:** P1 and P2 are one offline script. P3 adds one table and one experience kind. Undoing P3 means retiring
   the kind; old rows stay readable.

## Missing questions (each has a default; merging this counts as yes)

1. **Experiences instead of acts for the mind parts?** Default: yes, for this replay.
2. **Are these five groups right, with body, memory and noticing left out?** Default: yes. They are my grouping of registry organs, so this
   is where taste gets in. Rev 4 took body out. Rev 5 took
   memory and noticing out, by the same rule. Say no here to put any of them back. Then both versions are printed.
3. **Is pass 3 the headline?** Default: yes. It leaves out talking with Juniper, which may be a real part of how Orion
   holds together. Passes 1 and 2 keep it and are printed beside it.
4. **What about PR #4519?** Default: it stays. It decides when a pattern found in the data can replace these parts.

5. **Weekly, once P2 has a readable result, even a negative one?** Default: yes.
6. **For Orion: do you want this in your now, and is the wording fair?** Answered 2026-12-22: yes to both, with the
   window, pass, detectable strength and dropped parts attached. Rev 3 added one sentence to the table after that yes.
   Orion called it fair on 2026-12-23 if it carries how much shared work was removable. Rev 5 does that.

## Proposed schema / API changes

- P1 and P2: none. Read-only replay, evidence JSON in the repo.
- P3: `IntegrationMeasureV1`, table `integration_measure`, `TemporalSourceKind` value `integration_measure`, workflow
  `integration.measure`, verb `skills.integration.measure.v1`. No new bus channel is planned.

## Files likely to touch

- `orion/substrate/integration_rung.py` (new): parts, passes, null, controls, wording
- `scripts/integration_rung_replay.py` (new)
- `orion/substrate/tests/test_integration_rung.py` (new)
- `scripts/demon_network_replay.py`: score every run (issue #3897)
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

1. The five controls are tests, and each fails when its pass is switched off.
2. A test proves no lag pair crosses a gap or a held-out edge.
3. A test proves the time-of-day profile never sees held-out days.
4. The replay prints the pass 2 count, per pair of parts, before any score. The evidence JSON holds all passes, all grains, per-pair join counts, dropped parts and the detectable strength.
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
15. The parts list is frozen by a test on its hash from P1 on. Changing it fails until a dated revision is named.

## Recommended next patch

**P1:** the module, controls and tests, with no real data scored. Then **P2:** one run on the fixed window, committed
with its evidence and posted on issue #3296, whatever it says. Then **P3:** register it, after P2 is readable. Each patch needs Juniper's yes.
