# Recognize anyone Juniper has labelled, in one push

Status, 2026-12-24: Juniper said yes to this design and to a first build in the same pull request. She also said yes to storing new
face readings for her saved labelled pictures, once a trial looks right. Everything that changes what Orion believes comes in the
next pull request, and stays silent until she has checked real visits.

Builds on `2026-12-23-face-teaches-body-person-learning-design.md` ("the method"). Its method stays. This page changes the order,
adds the outdoor pictures and answers what was unknown there.

## Arsonist summary

Orion has the clue that works (the newer face model, AdaFace) and does not use it. The plan was to wait 14 days per camera for live
rows, then ask Juniper about 4 visits a day. That takes months, and the walkway may never get there: almost no face is readable.

So, in one push:

1. **Keep the pixels.** Outdoors we find a person at full size, look for a face, and save a 160-pixel copy. Then the good picture is
   gone. From now on every picture of a passing person outdoors is also kept at its own size. **(built here)**
2. **Get more and larger faces outdoors.** More pictures per pass, and the head enlarged before the face finder looks.
3. **Use the labels we have.** Read every saved labelled face with AdaFace, so the albums exist today and not in 14 days.
4. **One belief per visit,** for every camera and every labelled person.
5. **A correction reaches Orion** (issue #5788) before any new name is spoken.
6. **One sitting.** Juniper checks about 60 past visits at once.

## What we know now

**The room camera has its first confirmed second person.** On the night of 2026-12-23 to 24 Juniper confirmed who was at the laptop.

| Visit (Denver) | What the old face model said | What was true |
|---|---|---|
| 24th, 1:33 to 1:44 am | another labelled person 0.60, Juniper 0.43. The row: "Juniper (probably) and someone I don't know" | Both were there |
| 24th, 12:01 to 12:37 am | the same person 0.55, Juniper 0.49 | Both were there |
| 23rd, 4:56 to 6:24 pm | a third person 0.70, Juniper 0.64 | Juniper, and that person came by once |

- The faces told two people apart in one visit. But the visit has one line for both. A belief must be per person, not per visit row.
- **Near-ties are the normal case with the old model.** Every chat turn after the deploy that rested on a face had a lead under 0.05,
  and each one took away Orion's question "is that you?".

**Outdoors, almost nothing is readable.** Person crops of the last 14 days:

| Camera | Person crops | A face the old model could use | Half the bodies are shorter than |
|---|---|---|---|
| Walkway | 569 | 1 | 226 pixels (frame 2560 x 1920) |
| Doorbell | 564 | 84 | 349 pixels (frame 1920 x 1920) |

A body of 226 pixels has a face of about 20 to 30. In the saved 160-pixel copy it is about 15 to 20. So old outdoor body pictures
cannot be rescued. Only pictures taken from now on can.

**Does enlarging help? Yes, for faces up to about 20 pixels. Above that it changes little.**
`evals/face_model_trial/small_faces.py` shrinks 196 labelled face pictures to walkway size and reads them as they are and 3 times enlarged:

| Face width | Found, as it is | Found, enlarged | Named right, as it is | Named right, enlarged | Named wrong, as it is | Named wrong, enlarged |
|---|---|---|---|---|---|---|
| 12 px | 12 | 161 | 5 | 73 | 1 | 5 |
| 16 px | 147 | 186 | 82 | 106 | 6 | 6 |
| 20 px | 178 | 194 | 93 | 108 | 6 | 7 |
| 28 px | 192 | 195 | 103 | 104 | 8 | 8 |
| 40 px (192 pictures) | 189 | 192 | 108 | 100 | 8 | 7 |

At the saved size it names 100 right and 8 wrong. Twice enlarged is between the two. All rows, with one fixed bar as well:
`results/2026-12-24-small-faces.json`.

- **The gate this page set first is not fully met.** It said "with no more wrong names". At 12 and 20 pixels there are more: 5 against 1, and
  7 against 6. That is because more faces are read at all. Of the names given, the wrong share does not grow (1 of 6, then 5 of 78).
- **So part A enlarges only where the plain look found no face.** Every name read as it is today stays as it is. The new faces get their
  own model id and their own bar, and stay silent until the sitting in part C has checked them.
- These are sharp pictures made small. A real far-away face also has motion blur and video compression, so the real gain is smaller. How
  much smaller is only known from full-size outdoor pictures, which this pull request starts to keep.

**May saved copies and live faces share one album? Yes, for faces of 60 pixels or more.** The laptop had 303 faces with both a live
AdaFace vector and a saved copy (2026-12-24, one evening).

- The two vectors of one face are nearly the same: half the pairs are above 0.98 cosine, 95% above 0.968.
- Compared with the 16 labelled people, both named the same nearest person in 303 of 303.
- The quality length is the same too (median ratio 1.005).
- **Not shown for small faces.** Only 3 of the 303 were under 60 pixels, and those pairs were at 0.78 to 0.92. Outdoor faces are mostly
  that small. So a saved outdoor face under 60 pixels stays out of the shared album until it is measured outdoors.
- Nearly every picture is of one person at one camera. This says the two recipes agree, and nothing about telling people apart.

## Current architecture

As in the method page, plus:

| Part | Where | Today |
|---|---|---|
| Outdoor crop | `services/orion-vision-host/app/crop_embeddings.py` | Cut at full size, searched for a face, saved at 160 pixels, at most one per camera and label every 10 seconds |
| Laptop and office check | `services/orion-sql-writer/app/visit_faces.py` | Asks only "is this the usual person?", with the old model |
| Chat words | `orion/vision/room_visit.py`, `orion/situational/context.py` | "(from the face)" on any lead, and that also silenced the question |
| Delete | `services/orion-vision-host/app/picture_files.py` | Removes a picture's file when Juniper deletes it in the Hub |

## Built in this pull request

1. **Full-size outdoor crops.** At the doorbell and the walkway, every picture of a person who is new or has moved is saved at its own
   size beside its small copy, as `<thumb dir>/full/<same name>.jpg`. The 10-second limit does not hold those back, and neither does the
   "baseline" tier, because the first look at somebody is always a baseline one. No new column or message field: the small picture's
   reference leads to the big one. Deleting or pruning the small one removes both.
   - **Somebody who stays put** (box overlap 0.8 or more) gets one picture per 10 seconds, as before, and full size only for the first 5
     minutes. A Halloween skeleton once read as a person all night. Without this rule it would have filled the disk.
   - **A box wobbles.** Replayed over every stored outdoor person box (20,738 looks since 2026-10-15): of two looks in a row that
     overlap at least by half, 36% at the doorbell and 23% at the walkway overlap less than 0.8. So somebody standing often counts as
     moved. A looser rule (0.6) saves little: 2,614 instead of 3,255 full-size pictures on the worst day (2026-10-15, 4,778 looks).
     Letting the remembered box follow the person changes nothing either: 3,275.
   - **A cap:** 5,000 full-size pictures per camera and day, with one warning in the log. After it, small pictures go through the
     10-second limit again. The count is in memory, so a restart starts it again.
   - **One log line per full-size picture,** with the count so far. Orion can read it through the Docker door.
2. **A clear lead before a face may silence the question.** The words stay. A face takes away the question "is that you?" only when
   Juniper's face leads the next person by 0.05 or more, and leads in the newest 2 to 5 minutes too. A name Juniper gave, an album match
   and the live face check work as before. Replay of the whole rule over 13 laptop visits (823 minutes, 2026-12-24 12:05Z):
   the face said Juniper in 567 minutes, 542 of them on the full bar. 295 of the 542 still silence the question. With a chat turn every
   minute and the 20-minute pause between asks, that is 41 asks, against 31 today. **On real chat turns the effect is larger:** of the 17
   that night whose face said Juniper, 4 stay silent. The other 13 may ask, and the 20-minute pause lets about 4 of them through in 70
   minutes. That was a night with a second labelled person there.
   All ways of asking who is at one camera now share one pause. Before, "a face that does not match" and "somebody there, no face read"
   each had their own, so one sitting could be asked twice in 20 minutes. Each turn stores `perception_face_fit`: `clear`,
   `near_tie`, or `unmeasured` when a number is missing.
   When Orion does ask, the text says the face fits Juniper but does not settle it, so it no longer denies the Room line. It names only the
   reasons this turn measured: a near-tie, no measure, an older look, several people, or a live face check that did not recognize her.
3. **The trial script** for enlarging small faces.

## The next pull requests

**A. Better outdoor faces, and the albums.**
- The host enlarges the head part of a body crop 3 times when the first look finds no face. Those vectors get their
  own model id, so they are never mixed with others by accident.
- The walkway reader hands out more pictures while a person is in view (it gets 30 a second and passes on 2). The graphics card's
  time per picture (`run_ms_mean_last_100`) decides how many.
- A backfill reads the saved labelled face pictures (about 210 outdoors and in the office) with AdaFace and stores the result in the
  empty `adaface_*` columns, under a model id of its own. It follows `.agents/wiki/backfills.md`: list, snapshot, dry run, run. To
  undo it, clear the rows with that model id. No label changes.
- An alarm when the job that writes room visits stops. Today a dead job looks like a quiet room.

**B. One belief per visit, silent.** As in the method page (table `vision_visit_belief`, `shadow = true`), with two changes:
- a room visit is split into people first, so two people at the laptop get two beliefs
- the laptop compares with everybody's album, not only Juniper's

**C. The sitting, then speech.** One Hub page with about 60 past visits, picked at random from those Orion would have named. The
method page's bar stays: at most 1 wrong of 60 per clue, at least 20 on a camera, or that camera stays silent. A correction reaches
Orion as "At 9:12 I took this for X. Juniper says it was not" (issue #5788). Then the old rule is deleted in the same change.

**D. The walk.** Clips are recorded silently as in the method page. Not before A shows what faces can do outdoors.

## Missing questions

- Do a live and a saved vector of a face under 60 pixels agree? The doorbell and the full-size files give the pairs.
- How many of the room camera's near-ties go away with AdaFace? It named more people right in the trial, but no room visit with two
  known people has been scored with it. The night above is the first test.

## Proposed schema / API changes

- This pull request: one env key, `VISION_FULL_CROP_STREAMS`. No schema, channel or table change.
- A: a new model id string in existing columns. B: `vision_visit_belief` and `vision_clue_calibration`, as in the method page.

## What goes through cortex

Nothing here. Cameras seeing people is always-on perception. When Orion asks somebody a question, that is their chat turn.

## Files likely to touch

- A: vision-host `adaface_shadow.py`, `crop_embeddings.py`; vision-retina `sources.py`; a backfill script and the visit loop in orion-sql-writer
- B and C: the step 2 list in the method page. Past 20 files, so B and C are separate

## Privacy

Full-size pictures of people passing the house, visitors and children too, stay on athena beside the small ones, under the same
rules: kept until Juniper deletes them, or for `VISION_CROP_THUMB_RETENTION_DAYS`. No zone that forbids pictures gets one. The Hub does
not serve them. In the last 14 days that would have been about 40 pictures a day per camera, counting every look and
not only the ones that got a small picture. The busiest of those days had 125. **The worst day
on record would have been 3,255** (walkway, 2026-10-15, a figure that read as a person). The hard limit is 5,000 per camera in 24 hours, and a
restart starts that count again. Those are the numbers for Juniper's choice, not the 40 alone.

One gap, as with the small pictures today: if the message about a picture is lost, its files stay and no row leads to them, so the
Hub cannot delete them.

## Non-goals

- Rescuing old 160-pixel body pictures.
- Any new name spoken to Orion before B, C and issue #5788 are done.
- Full-size pictures from the laptop or the office. Faces there are large enough already.

## Acceptance checks

- After the deploy, a person passes the walkway or doorbell. `<thumb dir>/full` holds a file with the name of that row's `thumb_ref`, and
  its size equals the row's box. Anybody who can read the container's log sees the line `[CROP] walkway: full-size person crop N`.
  Person rows in `vision_crop_observation` for somebody new or moving, and no such line, means the writing is broken and not that the
  day was quiet. A write that fails also logs `full-size crop write failed`.
- Juniper deletes one outdoor picture in the Hub, and both files are gone.
- **The question, counted.** Fixed before the deploy. Window: from the deploy until 30 chat turns with a face reading on at least 3
  different days, or 14 days, whichever is first. Each turn now stores `perception_identity_ask` (reason, and asked or held back) and
  `perception_face_fit`. The query:

  ```sql
  SELECT p->>'perception_identity_ask' AS ask, p->>'perception_face_fit' AS face_fit, count(DISTINCT correlation_id)
  FROM (SELECT correlation_id, summary->'provider_status' AS p FROM cockpit_turn_sighting
        WHERE stage = 'situation' AND created_at >= :deployed_at) t
  WHERE p ? 'perception_face_fit' GROUP BY 1, 2;
  ```

  **Good, at any sample size:** no turn is `none` with a fit other than `clear`, unless the live face check had confirmed Juniper. One
  such turn is a bug. **Too much:** 3 or more asks within 60 minutes of one sitting (one visit row) where the camera saw one person. The 20-minute
  pause allows about 3 in an hour, so this means the pause was used up and the asking did not help. One such sitting is enough. Then the
  pause gets longer. Sittings run up to 191 minutes, so asks per sitting alone would only measure how long she sat there.

  The window ends after 14 days whatever was collected. Fewer than 30 turns, or fewer than 3 days: the two rules above still count, and
  no rate is claimed. The rule itself does not depend on chat turns: the replay over stored visits and the tests cover it.
  The coding session that follows this design runs both queries at the end of the window. Nothing alarms by itself:

  ```sql
  SELECT sitting, count(*) AS asked, max(in_an_hour) AS most_in_60_min, bool_or(people = 'several') AS several_people,
         count(*) FILTER (WHERE fit = 'near_tie') AS near_ties
  FROM (SELECT *, count(*) OVER (PARTITION BY sitting ORDER BY at RANGE BETWEEN interval '60 minutes' PRECEDING AND CURRENT ROW) AS in_an_hour
        FROM (SELECT correlation_id, min(created_at) AS at, split_part(min(summary->'provider_status'->>'perception_who_row'), '@', 1) AS sitting,
                     max(summary->'provider_status'->>'perception_who_people') AS people, min(summary->'provider_status'->>'perception_face_fit') AS fit
              FROM cockpit_turn_sighting
              WHERE stage = 'situation' AND created_at >= :deployed_at AND summary->'provider_status'->>'perception_identity_ask' LIKE '%:asked'
                AND summary->'provider_status' ? 'perception_who_row'
              GROUP BY correlation_id) asks) t
  GROUP BY sitting ORDER BY 3 DESC;
  ```

  **Replay numbers and live numbers are never compared.** 41 against 31 asks is one replay against another, with a turn every minute. Real
  turns come far less often. The live "before" is the night of 2026-12-24: 17 turns whose face said Juniper, and the face alone
  silenced the question on them. The live "after" is this window.

## Recommended next patch

A. Both measurements it waited for are on this page.
