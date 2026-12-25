# Your clues as evidence in who-is-this guesses

Status: PROPOSAL (proposal mode: identity / person model). Ticket: #3768.
Date: 2026-11-24.

## Arsonist summary

Orion guesses who someone is from two things: how much the picture looks like
a person's album, and who is usually on that camera. When a back is turned, the
album match is weak and Orion has to ask.

Juniper already tells Orion how she can tell. The "How could you tell?" box
(PR #3769) has 7 reasons saved: a white dog, a stroller, a purple puffy jacket,
shorty shorts, a tight ponytail, tall or short, walking with a usual companion, leaving the
house after dark. Nothing reads them.

This proposal makes those clues count as evidence, both for a name and against
it, and learns how much each clue is worth per person from her confirmed
answers. Her reason is the starting belief, never a hard rule.

If it does not name people correctly more often on replay than the album
alone, it does not ship.

## Current architecture

- **Albums.** `services/orion-sql-writer/app/vision_person_model.py`: one album
  of crops per named person (+1 "this is them", -1 "not them"), from her
  answers only. `attribute()` scores each unnamed cluster against each album
  and puts it in a band: accept ("probably X"), unsure (ask), reject.
- **Camera priors.** `orion/person_model/camera_priors.py`: who is usually on a
  camera. Used only when no album match is confident.
- **Facts.** `person_fact` rows (`orion/person_model/facts.py`), in her own
  words, shown and edited on the Hub People panel
  (`services/orion-hub/scripts/people_routes.py`). `person_record.py` already
  turns answered asks into `person_fact` rows.
- **One fact already changes a guess.** The age veto
  (`docs/superpowers/specs/2026-11-13-person-age-band-soft-veto-design.md`):
  each crop's stored SigLIP vector (an image embedding the camera already
  saves) is compared with text like "a photo of a child". Pure numpy, no model
  loaded. 83% right on named crops. It can only strike a name.
- **Story reasons.** `orion_ask.answer_detail->>'why'` on walkway story answers
  (PR #3769). Stored, shown back, read by nothing.
- **Companions.** Walkway stories link people who walked past together
  (`together_story_ids`).

## Missing questions

1. Which clue kinds can be read from a picture well enough to use? The age read
   is 83% right. A stroller or a white dog may read well; "shorty shorts" or a
   ponytail from the back may not. Patch 2 measures each one before it is used.
2. A reason mixes facts about the person ("I rarely push a stroller") with
   notes on this one picture ("it is dark out"). Patch 1 keeps the reason
   verbatim; the clue list in patch 2 is what separates them, and Juniper sees
   and edits it.
3. Clothes change. A jacket is a strong clue in winter and none in summer. The
   learned weight must forget: only recent confirmed sightings count
   (default: 60 days for clothes, no limit for a dog or a companion).

## Proposed schema / API changes

### Patch 1: reasons become facts (small, no change to guesses)

- `person_record.py` turns each story reason into a `person_fact` row on the
  person it is about: the name she typed, or for "Someone else" / "Not sure",
  the person Orion had guessed (the reason is still about them).
- Category `how_i_tell` (added to `orion/person_model/categories.yaml`, never
  asked as a question: `about_other: null`). Voice `story_reason`.
  `source_ref` = the ask id, so it is written once.
- Shows on the person's People page with the other facts. Removable there.

### Patch 2 revised (2026-11-24, after measuring live data)

The plan below assumed every clue needs a new picture reader. Live data says
otherwise:

- The detector already boxes `stroller` (since 2026-11-18) and `dog`. They need
  no SigLIP read: a clue is "a box of that kind in the same frame, within one
  person-height sideways".
- The walked-together link (`together_pairs`, >= 2 shared moving instants) misses
  most dogs: a dog is often a one-frame passage. So clues are read per frame,
  not from `together_story_ids`.
- Answer key: the person album (`vision_person_exemplar` +1, not also -1).
  That is ~99.8% crops of clusters she named that passed the album purity
  check, not pictures confirmed one by one. Good enough to measure; not perfect.
- Unit: a passage (one cluster, one stream, one minute). Frames of one walk
  past are not independent; per-crop counts overstated the evidence ~2x.

Measured with `services/orion-sql-writer/evals/run_clue_rates_eval.py`
(2026-11-18..24, 372 street passages; all stroller boxes fall in ~23 minutes,
so this is about 20 street stroller events in one week):

| clue | street rate | regulars (>= 10 passages) | weight of evidence |
|---|---|---|---|
| stroller | 7.8% | 0-4% | -3.4 for the most-seen regular; -0.5 to -1.4 for the rest (thin) |
| dog | 11.3% | 0-27% | -1.7 to +0.9 (person-dependent, positive for some) |
| named dog | 4.0% | 0-17% | -0.7 to +1.5 (weak) |

Street includes regulars not named yet, which shrinks weights toward 0.

So: stroller is evidence "not them" in direction, but the size rests on ~20
events; patch 3 must learn it per person from passages, not take these
numbers as fixed. Dog clues can point either way and stay low weight.
Clothes, hair and build still have no answer key: they wait for a labelled
set, and the SigLIP plan below applies only to them.

### Clothes and hair, measured (2026-11-25): not usable yet

`services/orion-sql-writer/evals/run_clothing_clue_eval.py` scores six generic phrases
from her reasons (puffy purple jacket, red hair, tight ponytail, blue denim shirt,
tights, shorts) against the SigLIP vectors already stored for every crop (minus a
neutral "a photo of a person"), per passage, person album vs street (AUC; 0.5 =
nothing). Answer key = the album, no new labels. Height and build are not
readable from one crop vector and were not tested.

Live, last 30 days (2,375 street passages, 14 album labels with >= 10 passages,
one of them a decoration kept as a control):

- No measurable lead. A person's own stated phrases, combined, reach AUC 0.67
  (110 passages; rank 1 of 14, next 0.59) over 30 days and tie at 0.64 over 14
  days; another stated set reaches 0.61-0.70 (rank 2). With 10-110 album passages a
  single AUC has a standard error of ~0.05-0.15, rank 1 of 14 happens by chance at
  p ~ 1/14, and "best case" is picked from several sets: none of this is
  distinguishable from 0.5.
- A summer phrase in November scores 0.33 for its person (31-433 passages): clothes
  clues are seasonal.
- The decoration scores 0.70 on "red hair": part of the read is light / camera.
- Conservative biases: the street side is the newest 20 crops of each unnamed
  cluster and can hold unnamed sightings of the same people (both pull AUC toward
  0.5); album crops with no cluster count each frame as a passage (n is smaller
  than printed).

For comparison the stroller clue is ~30:1 against a regular per sighting. So
clothes and hair are NOT wired into guesses. Re-run the eval as albums grow or the
season changes; a phrase needs a clear per-person lead before it is considered.

### Uniform or street clothes (2026-12-24): works, shipped as a veto

By 2026-12-24 there were 44 saved reasons. The most common clue nobody had measured was a work uniform:
"wearing amazon delivery outfit", "this guy is in street clothes and not a uniform".

Read the same way as the age band: each stored SigLIP body vector against "a work uniform" and against
"street clothes". Unit: one album group on one day.

- **It separates.** Uniform wearers against the other named people: AUC 0.97 on the walkway (190 against 621
  group-days, 130 of the 190 one person), 0.82 at the doorbell (25 against 439). The clothing phrases above
  never did that.
- **It cannot tell one uniform from another.** So the wrong name in the nightly check, a delivery person taken for the
  mail carrier, is not fixed by this.
- **Who wears one is learned** from the median of each person's own album days. No list of names or jobs.
- **Replay on her answered "Is this X?" cards** (`evals/run_uniform_veto_replay_eval.py`, 404 answers, 118 yes and
  286 no): it drops 23, all "no", and loses no right guess. That is the same with every album day and with only album days
  from before each card. Picking 23 cards at random would do that 3 times in 10,000. It is about 1 in 12 of the wrong questions.
- **10 of the 11 "no uniform" drops are about one person** (9 of 11 with only earlier days). So that half rests mostly on one uniform wearer.
- **The rule was changed after seeing replays,** so expect live to be somewhat worse. A rough script without
  the final guards dropped 32 (31 "no", 1 "yes"). The first version of the shipped code asked for three other
  uniform wearers. Only two exist besides the person asked about, so that half never spoke. Now two are enough, and what is normal in a
  person's own album is never held against them.
- **Held-out groups say it costs a little** (2026-12-25, nightly check with the rule on, 372 groups Juniper named, each guessed
  as if unnamed): it drops 14 guesses, 11 wrong and 3 right. So it loses about 2 in 100 right questions, not 0. With own days from 5: 405 groups, 12 dropped, 9 wrong and 3 right.
- **New answers cannot check it.** A question it drops is never asked. So the nightly check counts how often it speaks
  against the right person on album days from 2026-12-25 on, each judged only by the days before it, per person. It says "costs too
  much" when anybody with 20 or more is over 5% by more than luck explains. Tried on the days since 2026-12-01: 5 of 273, "ok".
  The people the rule leans on most are slow to judge: at December's rate 20 days take about 10 days for one uniform wearer,
  7 weeks for the second and 4 months for the third.
- **The two lines are not finely tuned** (2026-12-25). Moving either by up to 0.005 gives the same 23 drops, except a wearer line at
  -0.015, which loses the third wearer and all 11 "no uniform" drops. With only days before 2026-12-01 everybody gets the same kind.
- **Few pictures are not the problem so far.** The 23 dropped cards had 2 to 20 pictures each. A minimum of 3 would keep 20 drops, 5 would keep 12.
  No right answer is lost at any of these, so there is no minimum. But 549 of the 1,331 album days are one picture.
- **Other ways to build it give the same replay** (Orion's review): every reference person with 20 days on the camera drops 22 (19 with only
  earlier days), a kind per camera 22 (23), only the last 60, 90 or 180 days 23. All drop only "no". The album is 10 weeks old, so no season is tested.
- **A person near the line goes silent.** Above -0.02 is a uniform wearer, -0.03 or lower is not. One wearer reads -0.017, so
  without the gap a few odd days would have turned the rule around on them.
- **What it costs in the album:** held against the right person on 1 to 3% of days for people in street clothes, 2 of 35 for one
  uniform wearer and 3 of 17 for another. The last had too few days on that camera for the guard, which asked for 20.
- **Own days now count from 5, not 20** (Orion's third review, 2026-12-25). Whoever the rule can speak about (5 album days) is
  protected by what they have worn. The 3 of 17 becomes 1 of 17. The replay on 416 answers drops 23 with every album day, as before,
  and 22 instead of 23 with only earlier days. All "no". Judged forward in time the cost is the same either way: 17 of 1,030.
- **One picture is a noisier day.** Of those 17, 13 are days of a single picture (13 of 454), against 4 of 576 with more.
- **Five days can be too few to know what somebody wears.** The third wearer read as street clothes on their first two such
  days, then went silent, then read as a wearer from day 16. Nothing was held against them in that time. Asking for 10 days costs
  3 of the 23 good drops, so it stays 5.
- **The two lines belong to the committed text vectors.** A test fails when those change, and says to measure the lines again.
- **Guesses standing on 2026-12-24:** it would drop 27 of 754. Nobody has judged those.

Also measured the same day, with today's albums:

- The stroller and dog veto (patch 3) drops **0 of 404** and fails its own gate. In November it dropped 3 of 222. It does
  nothing now.
- Jacket, hair and shorts phrases still give no lead as a set.
- The same outfit on the same day, between groups the live rule had not already joined: at 1 wrong link in 100 it finds
  5% of the true ones. Weak. This leaves out the easy pairs, which were joined already.

### Patch 2 (original plan, SUPERSEDED 2026-11-25): a clue list per person, read from pictures

Kept as history; nothing below was built. Superseded by the measurements above:
strollers and dogs are detector boxes (no reader needed); clothes and hair
(`puffy_jacket`, `shorts`, `ponytail`, hair colour) are OFF the candidate list
until a re-run shows a per-person lead. There is no `clues.yaml`, no
`clue_read.py`, no `person_clue` table.

Which bar decides (2026-11-25): a clue is usable for identity only when it gives
a per-person lead over the street (weight of evidence for detector clues, AUC for
phrase reads, per passage, with n and uncertainty stated). The "80% read
accuracy" bar below is a read-quality check only: necessary, never sufficient,
and it needs a labelled set that does not exist. A clue that reads well but
gives no lead is dropped; a clue that gives a lead with poor reads is not trusted.

- `orion/person_model/clues.yaml` (committed, generic): the clue kinds that
  can be read, each with its text prompts, the same way the age read works.
  Starting set, from her 7 reasons: `stroller`, `dog_white`, `dog_any`,
  `puffy_jacket`, `shorts`, `ponytail`. Height and hair colour only if they
  pass the gate below.
- `orion/vision/clue_read.py`: pure numpy, like `age_band.py`. Crop vector +
  committed text vectors -> `{clue: present | absent | unclear}`.
- Gate per clue (offline eval on crops she has named, before it is used):
  right at least 80% of the time on crops where it is not `unclear`. A clue
  that fails is left out. Results go in the design PR, not in prose.
- `person_clue` (new table): `person_id, clue, stance (usually | rarely),
  source (her reason | Hub edit), created_at, removed_at`. Built from her
  `how_i_tell` facts by a short LLM pass that only maps her words onto the
  clue list (no new clues invented). Juniper sees and edits it on the People
  page. Nothing is stored unless it maps to a listed clue.
- Two clues need no picture read: `with:<person>` (from `together_story_ids`)
  and `at:<camera>/<hours>` (from the sighting's stream and time).

### Patch 3 as shipped (#3862, 2026-11-25): a veto, not a clue term

What shipped is narrower than the plan below. The guess is chosen exactly as
before; then the guessed name's clue log-odds (once per clue) is checked, and at
<= -2.3 an unsure guess is dropped (no "Is this X?") and an accept becomes unsure.
It never changes the name or raises a band, so it CANNOT raise a right-name rate:
the acceptance check below does not apply to it. Its own gate
(`evals/run_clue_veto_replay_eval.py`, her answered "Is this X?" questions):
dropped questions she said "yes" to <= 10% of her yeses, and the share of "no"
among dropped questions above her overall "no" share. Result: 3 dropped of 222,
all "no", 0 "yes" lost. Shipped on because it can only remove questions and the
replay lost no right one.

How thin it is (2026-11-25, per-camera start, #3905): 10 (person, clue) cells
clear 10 album passages; only one can veto on a single sighting (a regular never
seen with a stroller, 0/58; llr -3.08). Dog cells run -1.95 to +1.06 per sighting,
so a dog alone never reaches -2.3; dog stays in the set because two clues can add.
A neighbour pushing a stroller within one person-height in the same frame does
attach to the regular's crop; the worst case is one dropped question for that cluster.

Box quality: 31 of 31 recent stroller boxes checked by eye (2026-11-25), at least
29 clearly strollers, 2 too dark/small to judge. Stored boxes are already the
detector's own (score >= 0.35); no extra confidence cut.

Record: the veto stores nothing; vetoed guesses leave no row (log line and cycle
counters only). Her yes-rate before/after is measurable from `orion_ask` alone.

### Patch 3 (original plan): clues as evidence in the guess

- In `attribute()`: each person's score gets a clue term, added in log-odds
  (weights of evidence), after the album score and before banding:
  `clue term = sum over clues read on this cluster of log(P(clue | it is X) / P(clue | street))`.
- `P(clue | street)`: how often the clue reads on unnamed street clusters
  (last 30 days).
- `P(clue | it is X)`: starts from her stance (`usually` = 0.8,
  `rarely` = 0.05), then is updated by her confirmed sightings of X
  (Beta counts: her stance is worth 5 sightings). So her rule is the prior and
  her answers move it.
- Cap: the clue term can move a score by at most one band step. Clues alone
  never name anyone with no album match: a white dog is not enough for
  "probably X" if X's album says no.
- The guess carries `clues: [{clue, read, weight}]` so the reason is visible,
  and the ask card says it: "Back turned, white dog. Is this <name>?"

No bus or schema change in patches 1-2 beyond the new table and fact category.
Patch 3 adds `clues` to the guess dict that the Hub reads.

## Files likely to touch

- `orion/person_model/categories.yaml`, `services/orion-sql-writer/app/person_record.py` (patch 1)
- `orion/person_model/clues.yaml`, `orion/vision/clue_read.py`, `orion/vision/clue_text_vectors.json`,
  `scripts/generate_clue_text_vectors.py`, a `manual_migration_person_clue_v1.sql`,
  `services/orion-hub/scripts/people_routes.py` + People panel JS (patch 2)
- `services/orion-sql-writer/app/vision_person_model.py`, the ask card text (patch 3)
- Evals: `orion/person_model/evals/run_clue_read_eval.py`, `run_clue_guess_replay_eval.py`

## Non-goals

- No gender read, ever (same reason as the age design: it misgenders).
- No face recognition change. Albums stay as they are.
- No clues invented by Orion. Clues come from her words, mapped onto a fixed list.
- No naming from clues alone.
- Not for the office camera in patch 3 (its prior path was never replayed),
  same exemption as the age veto.

## Privacy, danger, rollback

- Data touched: her reasons (already stored), person facts, stored crop vectors.
  No new pictures, nothing leaves the host.
- Dangerous failure: two people who share clues (same dog, same jacket) get
  merged in guesses. Guard: the band cap, and her "not them" answers still
  block a name for that cluster.
- Off switch: `VISION_PERSON_CLUE_VETO_ENABLED` (`clue_veto_enabled` in
  `PersonModelConfig`; ships on); off = today's guesses exactly. It also turns
  itself off for a cycle when camera priors fail to load or the clue query
  fails (fail open: guesses as without it); the cycle summary then carries
  `person_clue_veto_error`, while a cycle that found nothing shows
  `person_clue_vetoes: 0` with no error key. Both live only in logs today (#3904).
- Patch 1 is additive facts; removing a fact on the People page undoes it.

## Acceptance checks

1. Patch 1: each of the 7 saved reasons appears once on the right person's
   People page (live query on `person_fact` where voice = `story_reason`).
2. Patch 2: per-clue read accuracy on her named crops, in the PR. Only clues at
   >= 80% are enabled.
3. Patch 3 replay on every story and who-is-this answer she has given:
   - right-name rate, album + clues vs album alone, overall and for
     back-turned / no-face clusters;
   - wrong-name rate must not rise (that is the dangerous one).
   Ships only if right-name rate rises and wrong-name rate does not.
4. Live, after 2 weeks: her "yes" rate on Orion's who-is-this asks, before vs
   after. Filed as a `verify-live` ticket.

## Recommended next patch

Patch 1: story reasons become `how_i_tell` facts on the right person. It
changes no guess, is useful on the People page on its own, and is what
patches 2-3 learn from.
