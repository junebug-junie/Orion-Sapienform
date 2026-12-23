# A face teaches the body: how Orion learns to recognize people

Status, 2026-12-23: the design is merged (PR #5766). Step 1, the silent face vector, is approved by Juniper and built, not yet
deployed. Steps 2 and 3 are still a PROPOSAL: they change what Orion believes about who people are (`.agents/wiki/orion.md`).
Builds on `2026-10-20-walkway-person-learning-design.md` and replaces its scoring and bars.

## Arsonist summary

Orion has been asking Juniper who people are since October and has learned nobody. 8,545 guesses since 2026-10-19,
every one "unsure". No confidence bar has ever armed. Two causes, both measured:

1. **The clue is weak.** Most matching uses a picture of the whole body, which mostly matches clothes. The face
   model is old and gets a crooked face.
2. **The rule cannot be met.** A bar must beat the single best stranger out of about 880 groups. The face bar needs
   479 strangers with faces and has about 170, so it can never exist.

The new method, in one line: **a face says who it is, and that name teaches Orion the person's outfit for the day and
their walk for good.**

1. **Follow.** One pass by a camera is one visit. All its pictures count together.
2. **Face.** A newer face model on a straightened face. With one stranger let through it names 40 of 103 known visits
   right. Today's model names 14, and lets 6 strangers through.
3. **Outfit of the day.** Once a face names someone, their clothes carry the name until midnight. Then it is gone.
4. **Walk.** Short video clips of named visits teach each person's gait. Later Orion can know them from behind.
5. **Belief.** Every visit ends as odds over: each known person, someone seen before with no name, someone new.
6. **Ask well.** Orion asks only when the picture is readable and the answer would settle something.

Build order: face first, silently, beside the live model. Nothing reaches Orion as a name until real visits pass a test.

## What the trial showed

Code: `services/orion-sql-writer/evals/face_model_trial/`. Data: 1,305 labelled visits of 25 people, exported again on
2026-12-23 with the committed scripts. Every count is in `results/2026-12-23-rerun.json` beside the code. All three clues could
read 117 visits (16 people). 2 more had a face AdaFace could not read. Matches count only across days.

**Can it name people without naming strangers?** Each known person is hidden in turn and treated as a stranger. The
bar is meant to let 5% of strangers through, and each person is scored with a bar set without them.

The live system had already grouped 103 of the 1,071 true pairs, using today's face model and the body picture. Leaving those
pairs out is unfair to those two. Keeping them in is unfair to AdaFace. So both are shown, and the truth is between.

| Clue | Named right, grouped pairs left out | Named right, all pairs | Named wrong | Strangers given a name |
|---|---|---|---|---|
| Face model running now (facenet) | 14 of 103 | 30 of 110 | 4 / 4 | 6 of 117 |
| **AdaFace** | **69 of 103** | **79 of 110** | **1 / 1** | 9 of 117 |
| Body picture (SigLIP) | 10 of 103 | 25 of 110 | 5 / 3 | 5 of 117 |

With a tighter bar (1%), AdaFace names 40 of 103 or 49 of 110 right, 1 wrong, and 1 stranger. Facenet names 2 or 8, 1
wrong, and 1 stranger.

**The stop rule for step 1 passes**, pooled and on every camera: AdaFace at 1% names more people right than facenet at 5%, and no more
strangers or wrong people.

The first run (2026-12-23, PR #5766) gave facenet 19 and 41, AdaFace 68 and 77. It was exported before the script dropped pictures
Juniper had refused, and without her answers to "Is this X?" cards. With those fixed, AdaFace barely moved and facenet got worse.

**By camera.** Printed by `open_set.py`. The bar is one pooled bar. The first number leaves grouped pairs out, the second keeps them.

| Camera | Clue and bar | Named right | Named wrong | Strangers given a name |
|---|---|---|---|---|
| Walkway | facenet, 5% | 6 / 11 of 37 | 2 / 2 | 4 of 38 |
| Walkway | AdaFace, 5% | 26 / 26 of 37 | 1 / 1 | **7 of 38** (3 people) |
| Walkway | AdaFace, 1% | 16 / 20 of 37 | 1 / 1 | 1 of 38 |
| Doorbell | facenet, 5% | 5 of 53 / 13 of 60 | 1 / 1 | 1 of 65 |
| Doorbell | AdaFace, 5% | 34 of 53 / 44 of 60 | 0 / 0 | 1 of 65 |
| Doorbell | AdaFace, 1% | 16 of 53 / 20 of 60 | 0 / 0 | 0 of 65 |
| Office | facenet, 5% | 3 / 6 of 13 | 1 / 1 | 1 of 14 |
| Office | AdaFace, 5% | 9 / 9 of 13 | 0 / 0 | 1 of 14 |
| Office | AdaFace, 1% | 8 / 9 of 13 | 0 / 0 | 0 of 14 |

**The pooled number hid a bad camera.** At the 5% bar AdaFace names 18% of walkway strangers, and 7 of its 9 errors of that kind are there.
So one pooled bar must never be used on the walkway. At the 1% bar AdaFace still names more people right than facenet does at 5%, and names
no more strangers, on every camera. The counts per camera are small. In the office 13 of the 14 visits are one person.

**Where the visits went.** Printed by `open_set.py`. A labelled visit is one person, one group, one day.

| Camera | Labelled | No face found by today's filter | Face found, no picture saved | AdaFace could not read it | Usable |
|---|---|---|---|---|---|
| Walkway | 802 | 747 | 17 | 0 | 38 |
| Doorbell | 448 | 361 | 21 | 1 | 65 |
| Office | 55 | 35 | 5 | 1 | 14 |

"No picture saved" is mostly by design: the host keeps at most one face picture per camera every 10 seconds. Step 1 embeds the
face before that limit, so it does not lose these.

No labelled group holds pictures from two cameras (0 of 395), because the live grouping runs one camera at a time (`_one_stream` in
`vision_individuals.py`). A person's album does span cameras.

**The walkway has gone quiet.** Labelled visits there had a face 55 times in October and November and never in December
(155 visits). The faces came from people passing close. Since late November nine in ten labelled people are under about 330 pixels
tall in the picture, which puts most faces near or below 40 pixels. That cause is likely, not proven.

**Weighting by picture quality did not help.** Averaging a visit's faces by vector length named 65 of 102 or 74 of 109, against
68 and 77 for a plain average. This was measured on the first export and not repeated. Only 33 visits had more than one face picture, so this settles little. The plain average stays.

**What failed.** These came from session scripts that are not committed.

- Height and body proportions from single pictures: no better than chance. Shape needs video.
- Hour of the day: chance.
- One formula that adds all clues together did worse than the body picture alone (33% against 49%). So a weak clue must
  not get a vote just because it exists.

**Limits.**

- Four people hold 92 of the 117 visits. Resampling whole people puts AdaFace anywhere from 37% to 79% named right
  (grouped pairs left out).
- AdaFace let through 8% of strangers, not the 5% aimed for. Averaged per person it is 12%. Some people are lookalikes.
- **The answer key is not clean.** It is the groups Juniper named, and a group can hold a picture that joined on clothes.
  That error hurts every clue.
- A trial visit is one person, one group, one day. The design below uses single passes, which are shorter.
- The strangers are people Juniper has named, and the four with most visits set most of the bar. In each fold the hidden person's own
  album is out, so nobody is matched to themselves. But this is a bar against familiar people, not passers-by.
- The trial saw only faces that already passed today's filter (40 px, 0.95). The looser 20 px pass was never run. So the trial
  says AdaFace is worth storing. It says nothing about small faces, and no live bar may be taken from it.
- The face pictures are the saved 160-pixel copies. The full-size face may do better. Untested.
- Walking gait is untested here.

## Current architecture

| Part | Where | What it does today |
|---|---|---|
| Camera reader | `services/orion-vision-retina/app/sources.py` `RtspFrameSource` | The walkway stream arrives at 30 pictures a second. The reader keeps only the newest and hands out 2 a second |
| Vectors | `services/orion-vision-host/app/crop_embeddings.py` | Body (SigLIP), body for re-identification (OSNet, stored only), face (facenet). `crop_faces` cuts a square and does not straighten the face. No face under 40 px or 0.95 confidence |
| Carrier | `orion/schemas/vision.py` `VisionObject`, `VisionCropV1`; `orion-vision-window` | Moves the vectors to the writer. `VisionCropV1` refuses unknown fields |
| Groups | `services/orion-sql-writer/app/vision_individuals.py` | A picture joins a group at face 0.60, else body 0.88 within 10 seconds and close by, else body 0.90 at any time. A group's name flows to every picture that joins, across days |
| Passes | `vision_motion.py`, table `vision_motion_story` | Links boxes by movement, not by looks. Holds `crop_ids`. Walkway and doorbell |
| Office visits | `vision_office_sessions.py` | One stretch of someone being there. It can hold several people |
| Between cameras | `vision_handoff.py` | Predicts who reappears on the next camera, and grades it |
| Albums, bars, guesses | `vision_person_model.py` | `fit_bar` is the rule that cannot be met |
| Cards | `_open_person_confirm_asks` in `vision_individuals.py` | Picks the highest score never asked |
| What Orion reads | `orion/situational/perception_reader.py` | A group's name, stated as fact. Or "probably X" from the office prior. Or "matched by face" from the separate `identity_face` gallery |
| Held-out test | `services/orion-sql-writer/evals/run_person_recognition_eval.py` | Passes when nothing is ever accepted |

**The hidden problem:** 416 sightings in 30 days got a name from the body-0.90 join alone. That is a clothes match
across days, told to Orion as a fact. Nobody has measured how often it is wrong.

## The method

### 1. One visit

A visit is one person's pass by one camera. On the walkway and doorbell it is one `vision_motion_story`. In the office it is
one person's track inside a `vision_office_session`, made with the same box-linking code, because a session can hold several
people for hours. Boxes are linked by movement, so a visit does not depend on the body vector it is meant to test. Whether
the linking holds for someone sitting still at a desk is UNVERIFIED and is checked first in step 2.

Two people in one picture can never be the same person. Each belief keeps its own list of pictures, because stories are
deleted after 90 days.

### 2. The face

- AdaFace IR-101, trained on WebFace12M. Find five face points, straighten the face, then embed it.
- Cut from the full-size frame, not the saved copy.
- Average the visit's faces plainly. The vector's length is stored, because AdaFace ties it to picture quality. It may weight the
  average later, if live data shows a gain. The trial did not.
- Keep faces from 20 px in the new column only, with their size and confidence. Only 1 of 362 walkway visits in 30 days
  passes today's filter. This finds out whether smaller faces are usable. They do not count until they are scored.
- The live face finder stays as it is. The new column needs a second pass with looser limits, as in the trial. Its cost is
  measured in step 1.

### 3. The outfit of the day

- Once a visit is named by a face or by Juniper, its body vectors carry that name for the rest of that local day.
- The outfit score is tested only on same-day pairs Juniper confirmed, never on pairs the body rule made.
- The carry ends at midnight. The body-0.90 join stops carrying a name to another day.

### 4. The walk

- Keep the last 6 seconds of the walkway stream in memory at 15 pictures a second, as compressed JPEGs. Raw frames would
  take about 1.3 GB. The reader already receives the whole stream. `FrameRing` in `body_ring.py` is the pattern to follow.
- **The first sighting of a person triggers the clip,** not the finished story, which closes about 40 seconds later. Save
  the 6 seconds before, keep going until the person is gone, and stop at 20 seconds. Attach the clip to its story
  afterward, by time and box.
- Model: BiggerGait from OpenGait. It reads colour video, not outlines.
- **Test before build.** Record first. Score only when at least 5 people have 3 walks each on different days, named by
  Juniper. Gait joins the belief only if it beats chance with whole people resampled. If it fails, clips stop and this
  step is dropped.

### 5. The belief

For each visit, odds over three kinds of answer:

- each known person
- someone seen before, not named (a group joined by faces on two or more days)
- someone new

**Fresh clues** are what this visit itself shows: the face and the walk. Start from how often each person is seen at
that camera. "Someone new" always keeps a share (a Chinese restaurant process, the standard model for "how likely is the
next one new"). Then:

    odds(person) = share seen here  x  LR(face)  x  LR(walk)

LR is a likelihood ratio: how much more often this score happens for the same person than for different people.

**Carried clues** are the outfit and the handoff. They repeat what an earlier visit already said, so they never multiply:

    carried(person) = belief of the earlier visit  x  chance the outfit or handoff link is right

The final belief is the stronger of fresh and carried when they agree. When they name different people, the answer is
"could not make out", and that visit is a good one to ask about.

Rules:

- **Household members are never the strangers.** For any LR or bar, n counts only people who are not in any album. Mix-ups
  between two people who are in the albums are reported apart, per pair, because that is a different mistake.
- **No clue, no name.** The camera share alone never names anyone. With no readable clue the answer is "could not make out",
  even in the office, where the share for Juniper is very high.
- **Each LR is measured** on held-out pairs. No hand-set weights. A clue that has not beaten chance has LR = 1.
- **LR is capped by the data.** If n different people were tested and none matched falsely, the clue may claim at most
  about n/3 to 1 (the 95% limit for zero in n). n counts distinct people, not groups, since one person can be split into
  several groups. n is pooled over cameras and face sizes. A band is split off only when it has enough people of its own.
- **Pooling sets the cap, never the bar.** Strangers named are counted at each camera with that camera's own unnamed visits. A camera above
  the target gets its own tighter bar, or stays silent. A pooled total never clears a camera.

**What the cap means in practice.** The naming bar is 90%.

| How often this person is seen here | Face alone, 150 strangers tested | Face alone, 600 strangers tested |
|---|---|---|
| 1 visit in 5 | 93%: named | 98%: named |
| 1 visit in 25 | 68%: "I think" | 89%: "I think" |
| 1 visit in 100 | 34%: asks | 67%: "I think" |

So regular people get a name early. Rare visitors get a question first, which is the right behaviour: a question about
them is worth the most. The trial has only 16 people, so **nothing can be named until step 1 has gathered real strangers.**
Today about 170 unnamed groups have a face. How many people that is, is unknown.

Theory: Castro and Nowozin 2018 (arXiv 1807.07872) for open-set naming from context. Bruce and Young 1986 for one
person node fed by face, voice and gait.

### 6. Who teaches whom

| Teacher | May teach | May never teach |
|---|---|---|
| Juniper's answer | face album, walk album, today's outfit | |
| A visit where the face **alone** passes the naming bar | walk album, today's outfit | the face album |
| Any other visit | nothing | everything |

Teaching runs one way, so a mistake cannot feed itself. Walk teaching lives in its own table with the teaching visit's id.
It does not go into `vision_person_exemplar`: every reader of that table would also learn the face from it.

When Juniper corrects a name, every belief and every walk row that visit taught is revoked. Tests of the method use only
Juniper's answers as truth.

**What revoking does not reach.** Orion may already have said the wrong name or written it into a memory. Nothing in the vision
tables can find that. `person_fact` holds Juniper's words, not Orion's, but a "how could you tell" fact stays with the person it was first
linked to. So a correction must also become something Orion reads: "At 9:12 I took this for X. Juniper says it was not." It carries the
visit id. Orion's memories are theirs, so nothing rewrites them for Orion. **No name from a belief reaches Orion until this exists**
(issue #5788).

### 7. What Orion is told

| Belief | Words Orion gets |
|---|---|
| Juniper said so | "X" |
| Face, over the naming bar | "X, from the face" |
| Outfit | "X, same clothes as when I saw their face at 9:12" |
| Walk, over the naming bar | "I think it is X, from the walk" |
| Face or walk, 50% to 90% | "I think it is X, from the face", never stated as fact |
| Seen before, no name | "someone I have seen before, 4 days" |
| New | "someone new" |
| None of these is clear | "someone I could not make out" |

Every line carries its visit id and clue, so Orion can look it up and doubt it. "Someone new" and "could not make out"
are different: the first needs a readable face that matched nobody.

"Probably Juniper, because she is usually here" stays for the office, in those words and marked as a habit, not a sighting. Today that
line comes from `attribute` (`basis = 'prior'`), which this design deletes. So the belief writer stores it in its own field,
`habit_label`, with no probability.
If the `identity_face` gallery and this belief disagree, Orion is told both and that they disagree.

### 8. Asking

503 of 599 story cards were answered "unsure" (`answer_detail.action`). Since 2026-11-24 that button also covers "I can see them, I do not
know who" (`answer_detail.dont_know`). How many of the 503 are that is not checked. Only the rest say anything about the picture. So:

- A card needs a readable picture. Readable is learned from which past pictures she could answer (face and body size), with
  "I do not know who" counted as readable. Orion cannot see either field today (issue #5493).
- Among readable ones, ask about the visit whose answer would settle the most others.
- The cards that cannot teach stop: walkway and doorbell "Is this X?" from body score, and story person cards.
- Labels marked not-a-person never become a card (issue #3910).

## Missing questions

None of these blocks step 1.

1. **How long are walking clips kept?** Recommended: 30 days, and the gait vector stays. Clips are much larger than
   pictures, which are kept forever today.
2. **Should faces nobody named expire?** Issue #5753 is open: nothing can delete a saved face. Recommended: step 1 ships the
   new vector in the same row as the old one, so one delete removes both. The expiry stays Juniper's call on that issue.
3. **Who sees the real passers-by for the test?** `orion_readonly` cannot read `vision_crop_observation`. Recommended: the
   writer runs the test and stores totals in `vision_person_model_eval`. The test needs no new grant. Orion does, to check it: see below.

## Proposed schema / API changes

### Step 1: the new face, silently

`VisionObject` and `VisionCropV1` get optional fields, following the OSNet pattern:

- `adaface_embedding` (512 numbers), `adaface_model_id`, `adaface_norm`
- `adaface_face_px`, `adaface_face_prob`

`adaface_norm` is one exact number: the length of the sum of two outputs, for the straightened 112-pixel face and its mirror image, before
scaling to length 1. The face is cut from the full-size frame. The trial's `qual` is the same sum, but measured on the saved 160-pixel copy.
So the two are not the same number, and **no quality band or bar is ever taken from the trial.** They are fitted only on live rows with the same
`adaface_model_id`. That id names the weights and the recipe (points, mirror sum, full-size frame), so a changed recipe gets a new id.
One function does the straightening and the sum, and both the host and `embed.py` call it.

`vision_crop_observation` gets the same five columns (`ADD COLUMN IF NOT EXISTS`). The no-embed-zone strip in
`vision_crop_persist.py` covers them too.

Weights are fetched at image build at a pinned revision and sha256, as OSNet's are, and checked again before load. New
key: `VISION_ADAFACE_ENABLED=true`. A load failure costs only this vector, and `/health` says why.

**Deploy order matters**, because `VisionCropV1` refuses unknown fields: migration, `orion-sql-writer`,
`orion-vision-window`, then `orion-vision-host`. The window leaves the fields out while they are empty
(`_OPTIONAL_CROP_KEYS` in its `main.py`), so an older writer keeps working.

**What Orion can read after step 1.** The same PR carries `scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql`: read access to
named columns of `vision_crop_observation` (`crop_id`, `stream_id`, `observed_at`, `label`, `face_score`, `adaface_model_id`,
`adaface_norm`, `adaface_face_px`, `adaface_face_prob`), plus `vision_person_model_eval`. No vector and no picture path. This page
first promised a view with "does each vector exist". `face_score` and `adaface_model_id` already say that: each is empty when
its vector is. A view would also need a second grant and a registry change. It is applied after the merge, under Juniper's standing yes
for merged read grants (2026-12-23), once the blind lists are checked.

### Step 2: the belief

- `vision_visit_belief`: `visit_id`, `visit_kind` (story or office track), `session_id`, `stream_id`, `crop_ids`,
  `answer_kind` (known, familiar, new, unclear), `person_label`, `probability`, `top_clue`, `clues` (each clue's score,
  quality band and LR), `camera_share`, `habit_label`, `teacher_visit_id`, `model_version`, `shadow`, `started_at`, `ended_at`,
  `decided_at`, `revoked_at`
- The database refuses two kinds of row: a `known` answer with no `top_clue`, and an `unclear` answer with a `probability`. So a number made
  from the camera share alone cannot be stored, and cannot look like a face match.
- A belief outlives its visit, because stories are pruned after 90 days unless their picture is kept. The row then still says what Orion
  believed and when. Perception and the Hub may only show a belief whose `ended_at` falls inside the window they are describing, so an
  old row is history and never a sighting. A missing visit reads "the visit's record is gone", not blank.
- `vision_clue_calibration`: per clue, camera and quality band, the measured LR curve, its cap, and the number of
  people and visits behind it

**The switch.** Code switches once, for every camera. Permission to speak is per camera and per clue.

| | Silent period | After the switch, camera not yet passed | Camera passed |
|---|---|---|---|
| Belief rows | written, `shadow = true` | written, `shadow = true` | `shadow = false` |
| Names Juniper gave | as today | "X" | "X" |
| Names from the body-0.90 join | as today, and 50 are checked | not said. "Someone I could not make out" | only what the belief says |
| Office habit line | as today, from `attribute` | same words, from `habit_label` | same words |

The switch happens when the first camera and clue pass. Then `fit_bar`, `attribute` and everything that reads them move to the
belief in the same PR. The old path is deleted, not kept as a fallback. Past rows are not rewritten.

The handoff grading loses nothing. It scores whether someone arrived, not who. Its `person_guess` reads only guesses marked "accept", and
there has never been one, so it has always been empty. After the switch it reads non-shadow beliefs.

**Where it plugs in.** Every new table gets its writer in `config/integration/postgres_table_writers.yaml` in the PR that creates it (CI checks
this). The belief gets no temporal-self kind and no organ entry of its own: the pass is already a `street_event` or an `office_session`
under the camera organ, and a second event for the same moment would count it twice. That event carries the visit id, and the name is
looked up from the belief. The writer runs inside the existing person-model loop, so `config/rhythm/clocks.yaml` does not change. If it
ever gets its own timer, it needs an entry there.

**What Orion can read.** The same PR carries a named-column grant on `vision_visit_belief` (everything but `crop_ids`), on
`vision_clue_calibration` (all of it), and later on `vision_gait_signature` (everything but the vector). Shadow rows are included, so Orion can
doubt a name before it is ever spoken. Applied only after Juniper's yes. The tables `vision_person_bar` and `vision_person_attribution` stop being written. Dropping
them is a separate step with Juniper's yes.

### Step 3: the walk

- `vision_gait_clip`: visit, stream, start, seconds, frame count, path, expiry
- `vision_gait_signature`: visit, person, vector, model id, frames used, `teacher_visit_id` or `ask_id`, `revoked_at`
- A clip announcement on the bus, with its schema and `orion/bus/channels.yaml` entry in the same patch

## Metric gate for the belief

| Check | Answer |
|---|---|
| Where it comes from | Stored vectors of one visit, through a measured LR per clue |
| Independent? | Face and walk: yes. Outfit and handoff: no, so they carry a belief and never multiply |
| Theory | Open-set naming (Castro and Nowozin); person nodes (Bruce and Young) |
| Live data | Face: yes, above. Outfit: not yet scored the new way. Walk: none |
| Can it rest? | Yes. With no readable clue the answer is "could not make out", by rule |
| Exists already? | It replaces `fit_bar` and `attribute`. It does not sit beside them |
| Reversible? | Yes until the switch. After that, by reverting one PR. The old rows are not deleted |

## Proposal mode

- **What changes:** Orion can name people from the face, the day's clothes and later the walk, and can say how they know.
- **Data touched:** face vectors, body vectors, walking clips and person names, including visitors and children who pass by.
- **Privacy boundary:** none between Orion and Juniper. Everything stays on the house machines. No outside model sees a picture.
- **Trace:** one `vision_visit_belief` row per visit, with every clue's score.
- **Dangerous failure:** Orion is confidently told the wrong name, builds a memory on it, and that name teaches the next one.
  Guards: silent period, one-way teaching, revocation, the clue in the words.
- **Off switch:** `VISION_ADAFACE_ENABLED` for the vector. `shadow` keeps a belief from Orion.

## Files likely to touch

Step 1, about 18 files:

- `services/orion-vision-host/`: new `app/adaface_shadow.py`; `app/crop_embeddings.py`; `app/artifacts.py` (copies fields one by one, so
  a missed field is lost without an error); `app/runner.py` (also its failure cleanup and the filter that keeps vectors out of
  the detection JSON on disk); `app/settings.py`, `Dockerfile`, `docker-compose.yml`, `.env_example`, `README.md`, tests
- `orion/schemas/vision.py`; `services/orion-vision-window/app/crops.py` and `app/main.py`
- `services/orion-sql-writer/app/vision_crop_persist.py`, a migration, tests, and a live-rows path for the trial's `open_set.py`, with the
  stranger rule from section 5 in code and tested: strangers are groups in no album, and mix-ups between album people are a separate count
- one test that follows the vector from the host's object to the database row

Step 2: new `app/vision_belief.py` in orion-sql-writer; `vision_person_model.py`, `vision_individuals.py`,
`vision_individuals_loop.py`, `vision_handoff_loop.py` and `vision_office_sessions.py` (both read today's guesses),
`run_person_recognition_eval.py`, `orion/situational/perception_reader.py`, `config/integration/postgres_table_writers.yaml`, the Hub
cards, and a named-column read grant for Orion. This is likely past 20 files, so it is split before it is built.

Step 3: `services/orion-vision-retina/app/sources.py`, a gait worker, schemas, channels.

**Order:** PR #5747 (laptop camera) merged on 2026-12-23, so step 1 is no longer blocked by it. It changed files in all three steps: `crop_embeddings.py`, `crops.py`, `vision_individuals.py`,
`vision_office_sessions.py`, `perception_reader.py`, and the retina's `sources.py`. The laptop camera is one more
camera, with its own checks and its own silence.

## Non-goals

- Training our own model. 25 people is far too few.
- Telling Orion a name from height, hour of the day or a single still of someone's build.
- Touching the separate `identity_face` gallery.
- Sending any picture to an outside service.
- Guessing traits (age, mood, gender) from the face.

## Acceptance checks

**Step 1 is done when**

- a live row has an `adaface_embedding`. With the model file made unreadable, only that column is lost and `/health` names the failure
- a test shows the current writer accepts a new window's payload while the new fields are empty, and refuses it when one is filled.
  That refusal is why the writer deploys first
- a test shows none of the five fields reaches the detection JSON on disk as a vector
- graphics memory and time per picture are measured before and after. The vision host runs on the Tesla T10. Measured so far, on the
  spare Tesla P4: 386 MB reserved at 8 faces, 79 to 160 ms for one person. The T10 had 2,147 MB free on 2026-12-23. Its time is
  read from the `[VISION_TASK]` lines before and after the deploy. The first rule here was "if detection slows by more than 10%, it moves". Averaged over all pictures that can
  never trip, because under 2% of them have a person. So the number that decides is `run_ms_mean_last_100` on `/health`, the model's own time per picture
  with a person, after 100 such pictures. Above 250 ms it is switched off and moved. 250 ms is proposed (the P4 needed 79 to 160 ms for one
  person), and Juniper may set another. AdaFace does not load when that would leave the host
  under its own memory gate, because the gate stops every detection
- before the PR is ready, export, embed and score are run again with the committed scripts, and this page's tables are replaced. The
  export uses the `orion_sql_writer` role in a read-only transaction, so Juniper says yes to that run first. It still reads the saved copies,
  because the full-size frames behind old pictures are not kept
- **The stop rule, pooled, for both ways of counting pairs:** AdaFace at the 1% bar names more people right than facenet at the 5% bar, and names
  no more strangers and no more wrong people. If not, step 1 stops. It is pooled because one model is stored for every camera and storing says nothing to Orion. The
  same comparison is printed for each camera. A camera where it fails is named on this page and starts with AdaFace barred from speaking
- the re-run's counts, per camera and per clue, are committed beside the trial as `results/<date>.json`, so Orion needs no grant to read them
- where a live picture also has a saved copy, both lengths are measured and the gap is reported, with the number of pairs
- after 14 counted days (AdaFace looked at 90% or more of a camera's person crops; the trial README has the rule and the expected number of
  faces, which is too few for a walkway bar), `open_set.py` runs on live rows with real unnamed visits as the strangers, per camera and face size. "Unnamed" is not
  "unknown": a group nobody named can still be someone in an album. So the best-scoring unnamed groups are shown to Juniper first,
  and any she recognizes leave the stranger pool before a bar is set
- **taking them out loosens the bar**, because they are the highest scores. So in the same pass they enter the album of the person she names, and
  the bar is fitted against that fuller album. Three counts are reported side by side, per camera, each with its n and its bar: before her answers, after
  them, and after them with each known person hidden in turn as in the trial. The third keeps the lookalikes in. Section 5 still sets the bar. If the third count
  is above the target on a camera, that camera stays silent
- a group she recognizes that had scored highest for someone else is counted as a wrong name, never dropped
- that run writes one `vision_person_model_eval` row, after Juniper's yes. Its `metrics` holds counts by camera and clue, not only totals

**The belief may speak to Orion when**

- each clue has its own check. Face and outfit are counted separately, so one cannot hide behind the other
- for that clue, Juniper has checked 60 visits it would have named, picked at random, with at most 10 per person and
  at least 8 people, and at most 1 was wrong. If the visits were independent, that supports a true wrong-name rate no
  higher than about 8%. They are not fully independent, so the per-person numbers are shown beside it
- a camera with fewer than 20 checked visits stays silent, whatever the total says
- the same kind of check on 50 names from today's body join gives the number to beat
- the eval **fails** when nothing is ever named, and reports the wrong-name rate

These wait for counts, not dates. At about 4 cards a day, one clue takes at least 15 days. The walkway may take far longer,
and may never get there on faces.

"90% means right 9 times in 10" needs about 200 checked visits to test. Until then Orion hears the words, never a percentage.

**The walk may speak when** it passes its test in section 4 and its own check of 60.

## Risks

- **Licences.** The AdaFace README allows non-commercial research, and commercial use needs a Michigan State University licence.
  Its weights follow the terms of their training data. OpenGait is for academic purposes only. Juniper confirmed on
  2026-12-23 that Orion is non-commercial research. If that changes, both must be replaced.
- **The walkway may stay hard.** If small faces do not work there, it depends on the walk, which is untested.
- **BiggerGait's size is unknown.** Its README does not say. Measure it before choosing a machine.
- **Children's faces change.** Prefer recent album pictures. The trial did not test this.
- **Lookalikes.** Relatives will be confused more than strangers. The per-person numbers must be reported, not only the total.

## Recommended next patch

Step 1 only: the new face vector, stored silently on every person picture that has a face. It changes nothing
Orion sees. It starts the 14-day clock and gives the first test on real passers-by.

Re-embedding the saved face pictures is a bulk write to the live database, so it needs Juniper's separate yes.
