# Recognize anyone: the build contract

Builds parts A, B and C of `2026-12-24-recognize-anyone-one-push-design.md` together. Method: `2026-12-23-face-teaches-body-person-learning-design.md`.
Juniper asked for the big version on 2026-12-24. Nothing here is told to Orion as a name until a camera passes the sitting.

## Why now

AdaFace vectors of live laptop visits against the labelled album (saved copies), 2026-12-24, read only:

| Visit | Best album match | Next |
|---|---|---|
| Laptop, 596 faces | 0.64 | 0.33 |
| Laptop, 763 faces | 0.50 | 0.26 |
| Laptop, 15 faces, a second labelled person (Juniper confirmed both were there) | 0.45 | 0.17 |
| Walkway, one face 20 px wide | 0.61 | 0.24 |

The old face model had these near 0.60 against 0.64. One evening and few people: this says the clue is strong, not what the wrong-name rate is.

## Parts and who owns which files

| Part | Files |
|---|---|
| 1. Eyes | `services/orion-vision-host/`, `services/orion-vision-retina/`, `services/orion-sql-writer/scripts/backfill_adaface_labelled.py` |
| 2. Belief | `services/orion-sql-writer/app/vision_belief.py`, the individuals loop, `orion/vision/belief_gate.py`, `orion/situational/`, `orion/vision/room_visit.py` |
| 3. Sitting | `services/orion-hub/` |

Tables: `services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql`.

## Contract between them

- **Vector ids.** `adaface_model_id` = `adaface_ir101_webface12m:<recipe>:2ea535a43877`. Recipes: `5pt-flipsum-fullframe-v1` (live today),
  `5pt-flipsum-fullframe-headx3-v1` (new: the head enlarged 3 times, only where the plain look found no face),
  `5pt-flipsum-savedcopy-v1` (the backfill of labelled saved face pictures). `adaface_face_px` is always in real frame pixels, never enlarged ones
  (for the backfill: pixels of the saved copy).
- **Belief id** = `<visit_id>#<n>`, n from 0, largest face group first. Clue names: `face`,
  `face_enlarged`, and `face_saved` (a name from saved copies of old pictures; no sitting picks it, so a live camera cannot pass on it).
- **A sitting** is started from the Hub: the Hub picks from `vision_visit_belief` rows with `answer_kind = 'known'`, not revoked, not checked before,
  up to 70 at random (60 must count, the rest is for "can't tell"), at most 10 per person; plus up to 30 sightings named by today's body join
  (`source = 'body_join'`, `was_told = true`). Order is shuffled, and the page does not say which source a card is from.
  Cameras that can reach 20 are filled to 20 first. An even split over four cameras would leave each at about 15, and none could pass.
  The picker counts as the gate does: a visit that could add nothing (a person with 10 right answers there) is not picked. Only
  visits that are over for 30 minutes are picked, because a picked visit is never decided again. The body-only sightings come from
  the same days as the picked visits, whole local days: an older date would tell her which kind a card is. "Over for 30 minutes" is
  measured from when the visit was decided, so a visit decided half way in an outage waits until the writer has decided it again.
- **Two names she merged are one person** to the gate and the picker (`kept_names` and `under_kept_names` in `orion/vision/belief_gate.py`),
  in the writer, the picker and the result page alike. A name that was merged into two different people is left as it is.
  "No, it was B" on a card for A counts for nothing after she merged A and B: not in the gate, and not as a "not" in the album.
- **Going on with a sitting** names that sitting. If it was finished on another device, the page shows its result and nothing new is picked.
- **An answer teaches the albums.** "right" makes the visit's pictures that person's (`visit_right`); that does not make a laptop picture live
  past its 30 days. "wrong" makes them not that person's
  (`visit_wrong`), and the person's she picked or typed. Undo takes them back at the next person-model pass.
- **A name she types** (Juniper's yes, 2026-12-25) makes a `person` row, the one a camera card would make, and Orion reads the name in the
  correction. Only when the check that keeps private names off GitHub knows every word of it (`wholly_known` in `orion/privacy/public_text.py`, asked
  with the rows that check loads). "mail carrier", "Quillon (neighbor)", a name in small letters or a pet's name stays
  on her answer, Orion hears "somebody else", and it teaches only the "not". Taken back, the row stays but no list shows it.
- **Past visits are decided again** when the albums grow (up to 14 days back), only while the belief is silent and not picked for a sitting. So the
  order of the deploy and the backfills does not matter for them. A belief decided over an hour after its visit was never told.
- **An answer** sets `verdict`, `true_label`, `answered_at`. `wrong` also writes one `vision_name_correction` row. Changing the answer back sets `withdrawn_at`.
- **The gate** (`orion/vision/belief_gate.py`) reads answered checks. A clue may speak on a camera when, over that clue and the current
  `model_version`, in finished sittings only: 60 checked, 8 people or more, at most 1 wrong, and that camera has 20 or more with at most 1 wrong. "unsure" does not count.
  `face-belief-v1` ended on 18 answers, 17 of them counted (at most 10 right ones per person), with 2 wrong, which can never pass. `face-belief-v2` (2026-12-30) gives no name from one or two faces under 60 px, and counts from zero.
- **Orion reads a correction** when `was_told` is true: "At 9:12 on the walkway your cameras took
  somebody for X. Juniper says it was Y." A name she called wrong is not told again.
- **What Orion can read** (`scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql`): two views that leave a name empty until its camera has
  passed and once Juniper called it wrong, and the corrections. `was_told` says that a name was told, not that the camera is good today. The time of
  a sitting's card is empty until she has answered it, because it would tell which kind of card it is.
