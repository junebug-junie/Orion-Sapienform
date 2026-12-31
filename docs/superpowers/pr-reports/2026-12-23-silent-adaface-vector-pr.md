## Why this exists

Orion's cameras cannot tell who people are, and the face model running now is a large part of why. In an offline test a newer one named 40 of 103 known visits right and gave a name to one stranger. Today's model named 14 right and gave a name to six strangers. This change stores the newer model's answer beside the old one, silently, so the two can be compared on real passers-by before anything is believed.

## The broader arc

"A face teaches the body" (`docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md`): a face names a visit, that name teaches the day's outfit and later the walk, and Orion says how they know. This is step 1 of 3. Steps 2 and 3 change what Orion believes and are still proposals.

## What came before

- PR #5766 was the design and the first offline test. This builds its step 1 and repeats the test with corrected labels.
- PR #2720 stored a second body vector silently beside the first. The new face vector follows the same pattern and shares its code.
- PR #5747 added the laptop camera and changed the same files. It merged first, so there is no conflict.

## Related tickets

- Nobody can delete one saved face or crop. The new vector sits in the same row as the old one, so one delete will remove both: issue #5753.
- A corrected camera name does not reach what Orion already said. That must be fixed before step 2 speaks any name, and this change speaks none: issue #5788.
- Orion cannot see which camera cards were answered "can't see". It matters for step 2's questions, not for this one: issue #5493.

## What this changes

- Person pictures from cameras that ask for faces get a second face vector, with the face's size, the finder's confidence and a quality number.
- After the grant below, Orion can count how many faces each camera gives and how good they are, and can read the results of the naming tests.
- After 14 days the test can be run on real strangers instead of known people pretending to be strangers.

## What this does not do

- It names nobody. Nothing live reads the vector, and a test checks that across every service.
- It changes no card, no album and nothing Orion is told.
- It does not re-embed old pictures. That is a bulk write and needs Juniper's own yes.
- It is not deployed. Speed on the live graphics card is not measured yet.

## Summary

- `app/adaface_shadow.py` on the camera host: finds a face down to 20 px, straightens it, runs AdaFace. Weights are pinned by revision and hash.
- Five optional fields travel from the host through the window to five new columns of `vision_crop_observation`.
- Any failure costs only these five fields. The model does not load without room on the card, and gives its memory back before the host would refuse a detection.
- A picture the model looked at carries the model id even when no face was found. So "no face" and "the model was off" are different rows.
- `export.py --live` and `open_set.py --live` score live rows with real strangers.
- A read grant for Orion. No vector, no picture reference.
- A pull now starts the database writer before the vision window, and holds the window if the writer fails.

## Outcome moved

The re-run passes the design's stop rule, pooled and on every camera: AdaFace with a tight bar beats today's model with a loose one. 117 visits, 16 people, counts in `results/2026-12-23-rerun.json`.

| Clue and bar | Right, grouped pairs left out | Right, all pairs | Wrong | Strangers given a name |
|---|---|---|---|---|
| Today's model (facenet), 5% | 14 of 103 | 30 of 110 | 4 / 4 | 6 of 117 |
| AdaFace, 1% | 40 of 103 | 49 of 110 | 1 / 1 | 1 of 117 |
| AdaFace, 5% | 69 of 103 | 79 of 110 | 1 / 1 | 9 of 117 |
| Body picture, 5% | 10 of 103 | 25 of 110 | 5 / 3 | 5 of 117 |

7 of the 9 strangers in the third row are at the walkway, so no bar may be shared between cameras. Four people hold 92 of the 117 visits, so these numbers are rough: 37% to 79% right when whole people are resampled. 69 of 103 is a count from this test, not a precision for the live cameras. The strangers are known people hidden in turn.

## Current architecture

The host stored one face vector (facenet, no straightening, nothing under 40 px or 0.95 confidence), one body vector, and one silent body vector (OSNet).

## Architecture touched

orion-vision-host, orion-vision-window, orion-sql-writer, the shared vision schema, one table, the deploy order list.

## Files changed

- `services/orion-vision-host/app/adaface_shadow.py`: the model
- `services/orion-vision-host/app/osnet_shadow.py`: the shared "silent model" class, split out of OSNet's. OSNet behaves as before
- `services/orion-vision-host/app/gpu.py`: how much memory is left above the host's limit
- `services/orion-vision-host/app/{crop_embeddings,artifacts,runner,main,settings}.py`, `Dockerfile`, `docker-compose.yml`, `.env_example`: wiring
- `orion/schemas/vision.py`, `services/orion-vision-window/app/{crops,main}.py`, `services/orion-sql-writer/app/vision_crop_persist.py`: carrying the fields
- `services/orion-sql-db/manual_migration_vision_adaface_v1.sql`: five nullable columns
- `scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql`: Orion's read access
- `scripts/service_rebuild_paths.yaml`: writer before window
- `services/orion-sql-writer/evals/face_model_trial/`: live scoring, the re-run's counts
- Tests, four READMEs, the design page, CI wiring

## Schema / bus / API changes

- Added: `adaface_embedding`, `adaface_model_id`, `adaface_norm`, `adaface_face_px`, `adaface_face_prob` on `VisionObject` and `VisionCropV1`, all optional. Five columns of the same names. `models.adaface_shadow` on `/health`.
- Removed: none
- Renamed: none
- Behavior changed: none for existing fields
- Compatibility notes: an older writer refuses a crop that carries a filled new field. The window leaves empty ones out, and the new deploy order starts the writer first.

## Env/config changes

- Added keys: `VISION_ADAFACE_ENABLED=true`, `VISION_ADAFACE_DIR=/app/models/adaface`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, both keys are in the live vision-host `.env`. The pre-push env check passed
- skipped keys requiring operator action: none

## Tests run

```text
vision-host, in its image, real weights on CPU: shadow models, memory gate, GPU index, scheduler: 96 passed
vision-host, whole suite, before the review fixes: 417 passed, 5 skipped, 6 failed. The same 6 fail on origin/main in this setup
  (test_model_manager_vlm_family needs the network; test_run_identity_face finds no faces)
sql-writer on a throwaway Postgres 16 with CI's migrations: test_vision_adaface_shadow, test_face_model_open_set_eval, test_vision_osnet_shadow: 55 passed
tests/test_adaface_is_silent.py: passed, now part of the gates that run on every pull request
vision-window test_crop_observations: 10 passed
sky_trail tests + test_apply_orion_readonly_grant: 90 passed
test_rebuild_affected_services: 114 passed, plus the new order test
check_postgres_table_writers: ok
```

One test carries a vector from the host's object through the real window code to the row. One runs the live export and score on real Postgres rows.

## Evals run

```text
export.py, embed.py, open_set.py on fresh labels, 2026-12-23: passes the stop rule (table above)
```

## Docker/build/smoke checks

```text
The new Dockerfile step was built on top of the current image: both files downloaded, both hashes matched, the real-weights test passed.
The full vision-host image was NOT built from this branch.
Tesla P4, not the live card: 254 MB weights, 346 MB peak, 386 MB reserved at 8 faces. One person: 79 to 160 ms.
```

## Review findings fixed

- Finding: the live export could count a visitor Juniper had refused as a stranger, when the refused picture had no face.
  - Fix: groups are looked up from every labelled picture, with or without a face.
  - Evidence: `test_live_strangers_are_only_groups_no_label_speaks_about` and the Postgres export test
- Finding: the new model could push the host under its memory limit, which stops all detection.
  - Fix: it does not load unless 400 MB is left above the limit.
  - Evidence: `test_it_does_not_load_when_that_would_stop_every_detection`
- Finding: the live score compared the models on different pictures.
  - Fix: a "same crops" score, plus counts of what each clue could not read.
  - Evidence: `test_live_json_holds_counts_and_no_group_ids`
- Finding: exporting twice into one folder left an old file that crashed or skewed the score.
  - Fix: the export deletes it.
  - Evidence: the Postgres export test
- Finding: "nothing live reads it" was checked in one service only.
  - Fix: the test scans every service and `orion/`.
  - Evidence: `tests/test_adaface_is_silent.py`

Orion's review, round 1 (answered on the pull request):

- "No face" and "model off" looked the same. Fix: the model id is set on every crop it looked at, and the export counts looks per camera and day.
- An unreadable card meant "load anyway". Fix: it now means "do not load".
- Nothing unloaded the model when the card filled up later. Fix: it lets go before a task is refused, and the task then runs.
- The writer stored a vector with missing numbers. Fix: it needs all five and exactly 512 values, or stores none.
- The reader check ran only on some pull requests and skipped SQL files. Fix: it runs on every one and covers them.
- Round 2: a crashed pass counted as "off". Fix: it is stored as `failed:<model id>`, and coverage counts looked, failed and off apart.
- Round 2: the memory release had only been tested with stand-ins. Fix: `release_drill.py` ran the real model, scheduler and memory gate on the Tesla P4. It passed. **The release is verified on that spare card only. On the live card (T10) it stays unverified until it really fires.**
- Round 2: nothing counted the 14 days, and a run without enough faces had no end. Fix: the export counts them, and the run ends after 28 calendar days either way.
- Round 3: counters reset silently on a restart, and a lifetime average hid a slow week. Fix: `/health` shows `counting_since`, and the deciding number covers the last 100 passes.
- Round 3: a missed end was invisible. Fix: the export prints the end date, and Orion can query it with the read grant.
- Nobody knew how many faces to expect. Measured on last week's saved pictures: see Risks.

## Restart required

Not yet. A deploy needs Juniper's yes. The pull applies the migration, then rebuilds 10 services because the shared schema changed: orion-sql-writer, orion-hub, orion-substrate-runtime, orion-thought, orion-vision-council, orion-vision-frame-router, orion-vision-host, orion-vision-retina, orion-vision-scribe, orion-vision-window. Restarting Hub cuts off any chat reply in flight.

```bash
git pull
```

After it:

1. Apply `scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql` under Juniper's standing yes for merged read grants, blind lists first.
2. `/health` `models.adaface_shadow.state` = loaded, `spare_mb_at_load` posted on the pull request, `gpu_hard_floor_refusals_total` still 0. Then one live row with an `adaface_embedding`.
3. Compare `inference_s` of `retina_fast` in the `[VISION_TASK]` lines, median and 95th percentile, over the same 13 hours of the day. Before: 24,516 tasks from 07:02Z to 19:55Z on 2026-12-23, median 0.802 s, 95th percentile 1.955 s (the machine was overloaded). That shows whether detection as a whole got slower. `run_ms_mean_last_100` on `/health` decides about this model (above 250 ms: off).

## Risks / concerns

- Severity: medium
- Concern: time on the live card (T10) is unknown. By the P4's numbers a picture with one person takes about 9% to 19% longer. Only 595 pictures in 7 days had a person, against about 42,000 detections a day.
- Mitigation: the design's "10% slower" rule could never trip as an average, because under 2% of pictures have a person. The deciding number is now `run_ms_mean_last_100` on `/health` after 100 pictures with a person. Above 250 ms, `VISION_ADAFACE_ENABLED=false`. That line is proposed, and Juniper may set another.

- Severity: medium
- Concern: the walkway will give few faces. In last week's saved pictures the looser finder found 13 in 170, none 40 px or larger, and today's filter found 0. A 1% bar needs 100 strangers, so 14 days will not give the walkway a bar.
- Mitigation: the design keeps a camera without a bar silent. The doorbell is where this step can teach something. Full-size frames may do better than the saved copies.

- Severity: low
- Concern: the design promised Orion a view. The file grants named columns instead, with the same facts. A view would need a second grant and a registry change.
- Mitigation: the design page now says this. `vision_person_model_eval` is opened whole, which includes people's labels and group ids.

- Severity: low
- Concern: AdaFace's terms allow non-commercial research only.
- Mitigation: Juniper confirmed on 2026-12-23 that Orion is that. If it changes, the model must go.

## PR link

See the pull request for branch `feat/silent-adaface-vector`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
