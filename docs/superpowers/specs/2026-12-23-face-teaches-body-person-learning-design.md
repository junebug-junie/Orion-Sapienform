# A face teaches the body: how Orion learns to recognize people

Status: PROPOSAL, 2026-12-23. Juniper asked for this design. It changes what Orion believes about who people are,
so it is in proposal mode (`.agents/wiki/orion.md`). Nothing here runs live. This PR adds the design and the offline
trial behind it. Builds on `2026-10-20-walkway-person-learning-design.md` and replaces its scoring and bars.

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
2. **Face.** A newer face model on a straightened face. On the same visits it puts the right person first 86 times
   of 102. Today's model: 52.
3. **Outfit of the day.** Once a face names someone, their clothes carry the name until midnight. Then it is gone.
4. **Walk.** Short video clips of named visits teach each person's gait. Later Orion can know them from behind.
5. **Belief.** Every visit ends as odds over: each known person, someone seen before with no name, someone new.
6. **Ask well.** Orion asks only when the picture is readable and the answer would settle something.

Build order: face first, silently, beside the live model. Nothing reaches Orion as a name until real visits pass a test.

## What the trial showed

Code: `services/orion-sql-writer/evals/face_model_trial/`. Data: 1,298 labelled visits of 25 people. 116 visits have a
face (16 people). 102 of those have a true match on another day (8 people). Matches count only across days, and never
between pictures the live system had already grouped.

**Can it name people without naming strangers?** Each known person is hidden in turn and treated as a stranger. The
bar is meant to let 5% of strangers through, and each person is scored with a bar set without them.

| Clue | Right person first | Named right | Named wrong | Strangers given a name |
|---|---|---|---|---|
| Face model running now (facenet) | 52 of 102 | 19 | 2 | 6 of 116 |
| **AdaFace** | **86 of 102** | **68** | **1** | 9 of 116 |
| Body picture (SigLIP) | 66 of 102 | 12 | 4 | 5 of 116 |

With a tighter bar (1%), AdaFace names 40 right, 1 wrong, and 1 stranger of 116. Facenet names 10 right.

**What failed.** These came from session scripts that are not committed.

- Height and body proportions from single pictures: no better than chance. Shape needs video.
- Hour of the day: chance.
- One formula that adds all clues together did worse than the body picture alone (33% against 49%). So a weak clue must
  not get a vote just because it exists.

**Limits.**

- Four people hold 91 of the 116 visits. Resampling whole people puts AdaFace's 5% result anywhere from 38% to 79% named right.
- AdaFace let through 8% of strangers, not the 5% aimed for. Averaged per person it is 12%. Some people are lookalikes.
- The strangers are people Juniper has named. Real passers-by are untested.
- The face pictures are the saved 160-pixel copies. The full-size face may do better. Untested.
- Walking gait is untested here.

## Current architecture

| Part | Where | What it does today |
|---|---|---|
| Camera reader | `services/orion-vision-retina/app/sources.py` `RtspFrameSource` | The walkway stream arrives at 30 pictures a second. The reader keeps only the newest and hands out 2 a second |
| Vectors | `services/orion-vision-host/app/crop_embeddings.py` | Body (SigLIP), body for re-identification (OSNet, stored only), face (facenet). `crop_faces` cuts a square and does not straighten the face. No face under 40 px or 0.95 confidence |
| Carrier | `orion/schemas/vision.py` `VisionObject`, `VisionCropV1`; `orion-vision-window` | Moves the vectors to the writer. `VisionCropV1` refuses unknown fields |
| Groups | `services/orion-sql-writer/app/vision_individuals.py` | A picture joins a group at face 0.60 or body 0.90. A group's name flows to every picture that joins, across days |
| Passes | `vision_motion.py`, table `vision_motion_story` | Links boxes by movement, not by looks. Holds `crop_ids`. Walkway and doorbell |
| Office visits | `vision_office_sessions.py` | One visit, one record |
| Between cameras | `vision_handoff.py` | Predicts who reappears on the next camera, and grades it |
| Albums, bars, guesses | `vision_person_model.py` | `fit_bar` is the rule that cannot be met |
| Cards | `_open_person_confirm_asks` in `vision_individuals.py` | Picks the highest score never asked |
| What Orion reads | `orion/situational/perception_reader.py` | A group's name, stated as fact. Or "probably X" from the office prior |
| Held-out test | `services/orion-sql-writer/evals/run_person_recognition_eval.py` | Passes when nothing is ever accepted |

**The hidden problem:** 416 sightings in 30 days got a name from the body-0.90 join alone. That is a clothes match
across days, told to Orion as a fact. Nobody has measured how often it is wrong.

## The method

### 1. One visit

A visit is one `vision_motion_story` (walkway, doorbell) or one `vision_office_session`. Both already exist. Stories link
boxes by movement, so a visit does not depend on the body vector it is meant to test. Two people in one picture can
never be the same person. A handoff graded `met` links two visits as a clue, never as a certainty.

### 2. The face

- AdaFace IR-101, trained on WebFace12M. Find five face points, straighten the face, then embed it.
- Cut from the full-size frame, not the saved copy.
- Average the visit's faces, weighted by the vector's length. AdaFace ties that length to picture quality.
- Keep faces from 20 px in the new column only, with their size and confidence. Only 1 of 362 walkway visits in 30 days
  passes today's filter. This finds out whether smaller faces are usable. They do not count until they are scored.

### 3. The outfit of the day

- Once a visit is named by a face or by Juniper, its body vectors carry that name for the rest of that local day.
- Same-day likeness is scored on same-day pairs that a face or Juniper confirmed, never on pairs the body rule made.
- The carry ends at midnight. The body-0.90 join stops carrying a name to another day.

### 4. The walk

- Keep the last 6 seconds of the walkway stream in memory at 15 pictures a second. The reader already decodes them.
  `FrameRing` in `body_ring.py` is the pattern to reuse.
- When a person walks through, save that stretch, cropped to the person. Make one gait vector per visit.
- Model: BiggerGait from OpenGait. It reads colour video, not outlines.
- **Test before build.** Record first. Score only when there are at least 5 people with 3 named walks each on different days. Gait
  joins the belief only if it beats chance with whole people resampled. If it fails, clips stop and this step is dropped.

### 5. The belief

For each visit, odds over three kinds of answer:

- each known person
- someone seen before, not named (a group joined by faces on two or more days)
- someone new

Start from how often each one is seen at that camera. "Someone new" always keeps a share (a Chinese restaurant process,
the standard model for "how likely is the next one new"). Then each clue multiplies the odds:

    odds(person) = how often seen here  x  LR(face)  x  LR(outfit today)  x  LR(walk)  x  LR(handoff)

LR is a likelihood ratio: how much more often this score happens for the same person than for different people. Rules:

- **Each LR is measured** on held-out pairs for that clue, camera and quality band. No hand-set weights.
- **No evidence means LR = 1.** A missing or poor face changes nothing.
- **A clue that has not beaten chance has LR = 1.** This is the lesson of the failed formula.
- **LR is capped by the data.** With n different people tested, no clue may claim more than n to 1. This is what lets
  a bar exist with 170 strangers instead of 479.
- **Outfit and handoff are not independent of the face that named them.** They pass on the naming visit's odds and can
  never raise them.

Theory: Castro and Nowozin 2018 (arXiv 1807.07872) for open-set naming from context. Bruce and Young 1986 for one
person node fed by face, voice and gait.

### 6. Who teaches whom

| Teacher | May teach | May never teach |
|---|---|---|
| Juniper's answer | face album, walk album, today's outfit | |
| A face-named visit | walk album (`source=face_taught`), today's outfit | the face album |
| A walk-named visit | nothing | everything |
| An outfit-named visit | nothing | everything |

Teaching runs one way, so a mistake cannot feed itself. When Juniper corrects a name, every `face_taught` row from that
visit is revoked. Tests of the method use only Juniper's answers as truth.

### 7. What Orion is told

| Belief | Words Orion gets |
|---|---|
| Juniper said so | "X" |
| Face, over the naming bar | "X, from the face" |
| Outfit | "X, same clothes as when I saw their face at 9:12" |
| Walk | "I think it is X, from the walk" |
| Seen before, no name | "someone I have seen before, 4 days" |
| New | "someone new" |
| None of these is clear | "someone I could not make out" |

Every line carries its visit id and clue, so Orion can look it up and doubt it. "Someone new" and "could not make out"
are different: the first needs a readable face that matched nobody.

### 8. Asking

Juniper answered "can't see" on 503 of 599 story cards. So:

- A card needs a readable picture. Readable is learned from which past pictures she could answer (face and body size).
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
   writer runs the test and stores totals in `vision_person_model_eval`. No new grant is needed.

## Proposed schema / API changes

### Step 1: the new face, silently

`VisionObject` and `VisionCropV1` get optional fields, following OSNet:

- `adaface_embedding` (512 numbers), `adaface_model_id`, `adaface_norm`
- `adaface_face_px`, `adaface_face_prob`

`vision_crop_observation` gets the same five columns (`ADD COLUMN IF NOT EXISTS`). The no-embed-zone strip in
`vision_crop_persist.py` covers them too.

Weights are fetched at image build at a pinned revision and sha256, as OSNet's are, and checked again before load. New
key: `VISION_ADAFACE_ENABLED=true`. A load failure costs only this vector, and `/health` says why.

**Deploy order matters**, because `VisionCropV1` refuses unknown fields: migration, `orion-sql-writer`,
`orion-vision-window`, then `orion-vision-host`.

### Step 2: the belief

- `vision_visit_belief`: `visit_id`, `visit_kind` (story or office), `stream_id`, `answer_kind` (known, familiar, new, unclear),
  `person_label`, `probability`, `top_clue`, `clues` (each clue's score, quality band and LR), `teacher_visit_id`,
  `model_version`, `shadow`, `decided_at`, `revoked_at`
- `vision_clue_calibration`: per clue, camera and quality band, the measured LR curve, its cap, and the number of
  people and visits behind it
- `vision_person_exemplar.source` also takes `face_taught`

At the switch, `vision_person_bar`, `fit_bar` and the old guess path are deleted, not kept as a fallback.

### Step 3: the walk

- `vision_gait_clip`: visit, stream, start, seconds, frame count, path, expiry
- `vision_gait_signature`: visit, vector, model id, frames used
- A clip announcement on the bus, with its schema and `orion/bus/channels.yaml` entry in the same patch

## Metric gate for the belief

| Check | Answer |
|---|---|
| Where it comes from | Stored vectors of one visit, through a measured LR per clue |
| Independent? | Face and walk: yes. Outfit and handoff: no, they pass on the naming visit's odds |
| Theory | Open-set naming (Castro and Nowozin); person nodes (Bruce and Young) |
| Live data | Face: yes, above. Outfit: not yet scored the new way. Walk: none |
| Can it rest? | Yes. With no readable clue every LR is 1 and the answer is "could not make out" |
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

Step 1, about 15 files:

- `services/orion-vision-host/`: new `app/adaface.py`; `app/crop_embeddings.py`, `app/runner.py`, `app/settings.py`, `Dockerfile`,
  `docker-compose.yml`, `.env_example`, `README.md`, tests
- `orion/schemas/vision.py`, `services/orion-vision-window/app/crops.py`
- `services/orion-sql-writer/app/vision_crop_persist.py`, a migration, tests, and the trial's `open_set.py` reading live rows

Step 2: new `app/vision_belief.py` in orion-sql-writer; `vision_person_model.py`, `vision_individuals.py`,
`run_person_recognition_eval.py`, `orion/situational/perception_reader.py`, the Hub cards.

Step 3: `services/orion-vision-retina/app/sources.py`, a gait worker, schemas, channels.

**Conflict:** PR #5747 (laptop camera) changes `crop_embeddings.py`, `crops.py` and `perception_reader.py`. Step 1 starts after it merges.

## Non-goals

- Training our own model. 25 people is far too few.
- Telling Orion a name from height, hour of the day or a single still of someone's build.
- Touching the separate `identity_face` gallery.
- Sending any picture to an outside service.
- Guessing traits (age, mood, gender) from the face.

## Acceptance checks

**Step 1 is done when**

- a live row has an `adaface_embedding`, and stopping the model costs only that column
- graphics memory and time per picture are measured before and after. The vision host runs on the Tesla P4, which was 96%
  busy with 2.7 of 7.7 GB used on 2026-12-23. If detection slows by more than 10%, it moves
- after 14 days, `open_set.py` runs on live rows with real unnamed visits as the strangers, per camera and face size

**The belief may speak to Orion when**

- at least 14 days of silent beliefs exist
- Juniper has checked 60 visits it would have named, picked at random, and at most 1 was wrong. That supports a true
  wrong-name rate no higher than about 8%. It is about 4 cards a day, in place of the cards that stop
- the same kind of check on 50 names from today's body join gives the number to beat
- odds are honest: of visits given 90%, about 90% are right
- the eval **fails** when nothing is ever named, and reports the wrong-name rate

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

Step 1 only, after PR #5747 merges: the new face vector, stored silently on every person picture that has a face. It changes nothing
Orion sees. It starts the 14-day clock and gives the first test on real passers-by.

Re-embedding the saved face pictures is a bulk write to the live database, so it needs Juniper's separate yes.
