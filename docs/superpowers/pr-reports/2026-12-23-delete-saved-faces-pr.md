# Delete saved faces and person pictures, and let unnamed ones expire

**New database rights in this pull request.** Merging gives `orion_sql_writer` UPDATE on
`public.vision_ask_picture_verdict` and `public.vision_individual_reanchor`. The pull applies them
(`scripts/apply_service_grants.py`). No migration.

**The expiry starts by itself.** Once orion-sql-writer and orion-vision-host run this, pictures of unnamed people
on the laptop camera (stream `carbon`) are deleted for good at 30 days old. No other camera.

## Why this exists

Every face and person picture the cameras save is kept forever, and nothing could delete one. That includes a
visitor or a child who leans in front of the laptop.

## The broader arc

Orion learning who people are from the cameras: the walkway person-learning design
(`docs/superpowers/specs/2026-10-20-walkway-person-learning-design.md`), then the laptop camera. This is the way
out of that store. It does not finish the arc.

## What came before

- PR #2709 split a group when Juniper said a picture was someone else. Its split records keep copies of the old
  averages, so a delete has to clean those too.
- PR #5747 put the laptop camera live and saves its visitors. Orion raised the missing delete in its review.
- PR #5766 (merged) is the design that would train on the kept pictures of the other cameras. That is why the expiry is not on for them.

## Related tickets

- There was no way to delete one saved face or crop for any camera; this builds the answer Juniper gave on
  2026-12-23, a button and an expiry: issue #5753.

## What this changes

- On Hub's "People Orion knows" card, each person has "Saved pictures". Delete one, or everything of that person.
  The confirm step counts the picture files and face vectors and says it cannot be undone.
- "Pictures of people without a name" lists the rest, for every camera, and old pictures sorted into nobody.
- Pictures of unnamed people on the laptop camera go after 30 days, by the same path.
- "Deleted" is shown only when the files are confirmed gone and the rows are changed. Anything else says so.

## What this does not do

- It does not reach these copies: hourly camera frames (14 days), the camera frame buffer (about a minute), the
  percept store (1 hour), orion-bus-mirror's raw log (24 hours, crop messages with vectors), Postgres backups,
  Juniper's own enrolled face (`identity_gallery`), old re-anchor snapshot files under `/tmp`, thumbnails of
  non-person crops whose row was pruned before this, and pictures a browser cached before this deploy (one day).
- Crops from before 2026-10-16 name no individual. One goes with a person only when it can only be theirs. The others
  stay, are counted in the confirm step, and can be deleted one at a time.
- Everything in a person's camera group goes, even if someone else's picture was sorted in. The confirm step says so.
- Facts and the name of a person stay. A dog or car linked to them is listed with its own Delete.
- Orion's guesses ("probably X") do not count as X's pictures.
- After a delete, undoing an older split of that individual cannot restore its old average.
- UNVERIFIED on the running system: nothing was deployed and no live delete was run. `orion_readonly` may not read
  the crop table, so live counts and the largest live group were not measured.

## Summary

- `orion-sql-writer` owns the delete: it takes the camera readers' locks, works out which files nobody else uses,
  has the files removed, then changes all rows in one transaction.
- `orion-vision-host` removes the picture files on request. Hub keeps SELECT and a read-only mount.
- Files first, rows second: a failure leaves the rows, so the same request works again.
- Per-camera expiry setting, `carbon=30`.
- `_prune` keeps visits (and unnamed individuals) of a moment that still has an unsorted old person crop.
  Without them nobody can tell whose it is. Those visits turn 90 days old from about now.

## Outcome moved

A chosen face can be removed from the folder, the table, the album and the averages. Before: impossible.

## Current architecture

`vision_crop_observation` holds body and face vectors. Thumbnails are files named by their content, so two rows can
share one. `_prune` skips people (`VISION_CROP_RETENTION_KEEP_LABELS=person`), and thumbnails never expire.

## Architecture touched

Hub -> `orion:vision:saved_pictures:delete` -> orion-sql-writer -> `orion:vision:picture_files:delete` ->
orion-vision-host -> reply -> rows -> reply -> Hub. The expiry is its own loop, not inside `_prune`: a bus call must
not wait inside the reader's transaction.

## Files changed

- `orion/person_model/saved_pictures.py`: what "everything saved of" means; Hub counts with it, the writer deletes with it
- `orion/schemas/vision.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`, `config/integration/organs.yaml`: the contract
- `services/orion-sql-writer/app/vision_saved_delete.py`: the delete; `vision_saved_delete_loop.py`: listener and expiry
- `services/orion-sql-writer/app/vision_individuals.py`: the prune guard
- `services/orion-vision-host/app/picture_files.py`, `app/main.py`: removes the files
- `services/orion-hub/scripts/saved_pictures_routes.py`, `static/js/saved-pictures.js`, `static/js/people.js`, `templates/index.html`: the button
- `services/orion-hub/scripts/ask_routes.py`, `motion_story_routes.py`: camera pictures are no longer cached by the browser
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`: the two rights
- `config/metrics/metric_definitions.lock.json`: re-locked
- settings, `.env_example`, compose, READMEs, tests and three CI workflows

## Schema / bus / API changes

- Added: `VisionSavedPicturesDeleteV1`, `VisionSavedPicturesDeleteResultV1`, `VisionPictureFilesDeleteV1`,
  `VisionPictureFilesDeleteResultV1`, `VisionFaceFrameSpanV1`; the two request channels above and their reply channels;
  `GET /api/saved-pictures`, `/count`, `/unnamed`, `POST /api/saved-pictures/delete`
- Removed: none
- Renamed: none
- Behavior changed: picture routes send `Cache-Control: no-store`; the prune guard above
- Compatibility notes: a side that is not deployed yet shows as "Not deleted", never as deleted

## Env/config changes

- Added keys: orion-sql-writer `VISION_SAVED_PICTURES_DELETE_ENABLED=true`, `VISION_PICTURE_FILES_DELETE_TIMEOUT_SEC=30`,
  `VISION_UNNAMED_PERSON_EXPIRY_DAYS=carbon=30`; orion-vision-host `VISION_PICTURE_FILES_DELETE_ENABLED=true`;
  orion-hub `HUB_SAVED_PICTURES_DELETE_TIMEOUT_SEC=180`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-sql-writer orion-vision-host orion-hub`, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
Throwaway Postgres 16 on 127.0.0.1:55517, never the live one. Names in the tests are made up.
services/orion-sql-writer: pytest tests/test_vision_saved_delete_pg.py                       35 passed
  (the same file against the code from before the reviews: 19 failed, 16 passed)
services/orion-sql-writer: pytest the split, reanchor, person, story, office, motion and saved_delete files   306 passed
services/orion-sql-writer: pytest tests   (no Postgres)                                      1501 passed, 463 skipped
services/orion-hub: pytest test_saved_pictures_routes, test_people_routes, test_ask_routes,
  test_walkway_stories_js, test_motion_story_routes                                          168 passed, 1 skipped
services/orion-hub: Chromium, saved pictures, people panel, hub home                         20 passed
services/orion-vision-host, in its own image: pytest tests/test_picture_files.py             12 passed
```

The vision-host tests need torch and do not run in CI. Its whole folder has 5 failures in `test_run_identity_face.py`,
the same 5 on main in that image. Breaking the code on purpose, 14 ways (before the review fixes): the tests caught 13;
the 14th (a lock kept after "busy") got a stricter test that catches it.

Those runs are from before main was merged in on 2026-12-23 (278 commits, one conflict, in the generated metric lock,
rebuilt with `check_definition_drift.py --update`). After the merge, only the tests listed in the next block were
repeated by hand; CI covers the Postgres and browser ones.

```text
services/orion-hub: pytest test_saved_pictures_routes, test_people_routes, test_ask_routes,
  test_motion_story_routes                                                     120 passed, 44 skipped
services/orion-sql-writer: pytest test_vision_saved_delete*, test_vision_individuals*   31 passed, 31 skipped (need Postgres)
tests/test_metric_definition_drift.py                                           63 passed
```

## Evals run

```text
No eval covers deletion. Timing on made-up data (220,000 crops, about nine times the 24,400 in the ticket):
one picture 0.9 s; one unnamed person 4.5 s; a person with 10,000 crops 17 s; one expiry batch of 200 2.8 s. File removal not included.
```

## Docker/build/smoke checks

```text
75 static gates from the CI workflows: pass. No image built, no container of Orion's started or restarted.
```

## Review findings fixed

Two review rounds by a separate agent.

- Finding: deleting the last grouped picture left older ones unreachable, and "everything" missed most of a visit's old crops.
  - Fix: old crops are matched when they can only be theirs, otherwise counted and shown.
- Finding: deleting one picture erased Juniper's answer about another one from the same visit.
  - Fix: only refs of the deleted crops are touched.
- Finding: the expiry would delete a named person's camera frames for hours around a stranger's visit.
  - Fix: frames go only within 2 seconds of a deleted crop.
- Finding: one delete loaded every vector of the group (2.3 GB at 30,000 crops).
  - Fix: vectors are read in chunks, and subtracted for big groups.
- Finding: whole-scene pictures in other people's stories, story-card answers and later split records kept copies.
  - Fix: all three are cleaned.
- Finding: a lost lock or an unreadable reply was shown as "Not deleted".
  - Fix: the locks are checked again before the rows; unknown is shown as unknown.
- Finding: after 90 days visits are pruned, and old pictures would silently drop out of every count.
  - Fix: the prune guard, a reported count, and Hub lists of unsorted and orphaned pictures.
- Finding: deleting one of two people made an unclear picture look like the other's; two groups of one person hid theirs.
  - Fix: the visits stay while such a picture exists; a person's own groups are one person.
- Finding: "Show more" skipped pictures after a delete.
  - Fix: pages start after the last one shown.

## Restart required

```text
orion-vision-host, then orion-sql-writer, then orion-hub. Each needs Juniper's yes. The pull applies the two rights first.
```

## Risks / concerns

- Severity: high. Deleting is for good. Mitigation: a confirm step with a fresh count, files checked against every other
  row, and nothing reported before it is confirmed.
- Severity: medium. The expiry needs no click. Mitigation: laptop only; a typo in the setting deletes nothing;
  `VISION_UNNAMED_PERSON_EXPIRY_DAYS=` switches it off (needs a restart).
- Severity: medium. The camera reader waits while a delete runs, up to minutes for a person with thousands of pictures.
- Severity: low. A frame kept from a moment with two people goes when either of them is deleted.
- Severity: low. Unnamed individuals with an unsorted old crop now stay in the matcher past 90 days. How many: not measured.

## PR link

Not opened.
