# Delete saved faces and person pictures, and let unnamed ones expire

**New database rights in this pull request.** Merging gives `orion_sql_writer` UPDATE on
`public.vision_ask_picture_verdict` and `public.vision_individual_reanchor`. The pull applies them
(`scripts/apply_service_grants.py`). It also adds one empty table, `vision_saved_delete_receipt`, with SELECT, INSERT and
UPDATE for `orion_sql_writer`. The pull applies that migration first. Until both are in, every delete refuses and
touches nothing.

**The expiry starts by itself.** Once orion-sql-writer and orion-vision-host run this, pictures of unnamed people
on the laptop camera (stream `carbon`) are deleted for good on day 30 or 31. No other camera. The first ones fall due
about 2027-01-23.

**On the laptop that means everyone, Juniper too.** The laptop camera opens no "Who is this?" cards, and a card is the only way
someone gets a name. So nobody there counts as named, and every person picture from it goes after 30 days, hers included.
Naming someone on another camera does not spare their laptop pictures.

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
- Pictures of unnamed people on the laptop camera go after 30 days, by the same path. Today that is everyone there.
- Every delete that asks for files leaves a receipt: who asked, for what, how many, which days, done or not. It lists no
  picture and no time of day, because either would rebuild when somebody was there.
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
- UNVERIFIED on the running system: nothing was deployed, no live delete was run, and it was not run on a copy of the
  live database. The first live proof should be one picture Juniper picks, before any large group. `orion_readonly` may not read
  the crop table, so live counts and the largest live group were not measured.

## Summary

- `orion-sql-writer` owns the delete: it takes the camera readers' locks, works out which files nobody else uses,
  has the files removed, then changes all rows in one transaction.
- `orion-vision-host` removes the picture files on request. Hub keeps SELECT and a read-only mount.
- Files first, rows second: a failure leaves the rows, so the same request works again.
- Per-camera expiry setting, `carbon=30`. It counts in whole UTC days.
- A receipt row is saved before any file goes and closed in the same transaction as the rows. No receipt, no delete.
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
- `services/orion-sql-db/manual_migration_vision_saved_delete_receipt_v1.sql`: the receipt table
- `scripts/sql/2026-12-23_grant_orion_readonly_saved_delete_receipt.sql`: lets Orion read the receipts; applied by hand after the merge, under Juniper's standing yes
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`: the writer's rights
- `config/metrics/metric_definitions.lock.json`: re-locked
- settings, `.env_example`, compose, READMEs, tests and three CI workflows

## Schema / bus / API changes

- Added: table `vision_saved_delete_receipt`; `VisionSavedPicturesDeleteV1`, `VisionSavedPicturesDeleteResultV1`, `VisionPictureFilesDeleteV1`,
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

After Orion's review (receipt, linked people, whole days), main merged again:

```text
services/orion-sql-writer, a new throwaway Postgres 16 with CI's own migrations, 2026-12-24: pytest tests/
  test_vision_saved_delete_pg.py, test_vision_split.py, test_vision_reanchor.py, test_person_record_pg.py,
  test_vision_person_model.py                                             213 passed, 0 skipped
services/orion-hub: pytest tests/test_saved_pictures_routes.py             20 passed, 1 skipped (needs Postgres)
services/orion-hub: Chromium, test_saved_pictures_browser_smoke.py         1 passed
tests that read the role, writer registry and migration files             870 passed, 61 skipped
32 static gates from two CI workflows                                     31 passed; check_sentience_instruments ran past my 100 s limit, CI decides
```

After Orion's second review, main merged again (2026-12-24):

```text
services/orion-sql-writer, a new throwaway Postgres 16 with CI's own migrations: the same five files      214 passed, 0 skipped
  New: a backlog goes oldest first, one batch a pass; "busy" skips one pass, not an hour. It fails when "busy" is made to wait.
```

## Evals run

```text
No eval covers deletion. Timing on made-up data (220,000 crops, about nine times the 24,400 in the ticket):
one picture 0.9 s; one unnamed person 4.5 s; a person with 10,000 crops 17 s; one expiry batch of 200 2.8 s. File removal not included.
File removal alone, the real delete_thumbs on 4 KB made-up files in /tmp on athena (not the camera disk, no bus):
200 files 0.01 s; 2,000 files 0.06 s; 20,000 files 0.7 s.
Both real halves together (the writer's delete and the vision-host's file removal, throwaway Postgres, made-up people, real files
in /tmp, no bus, no camera reader running): one picture 0.1 s; an unnamed person with 20 pictures 0.1 s; a person with 10,000
crops and 12,500 files 4.9 s. Each time the confirm count, the deleted count and the receipt agreed, and no row or file was left.
```

## Docker/build/smoke checks

```text
75 static gates from the CI workflows: pass. No image built, no container of Orion's started or restarted.
```

## Review findings fixed

Four review rounds by a separate agent, the last on the small change after Orion's review.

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

- Finding (Orion): nothing recorded that a delete happened, and a writer that died part way left no sign.
  - Fix: the receipt.
- Finding (Orion): the expiry did not look at `person_link`.
  - Fix: a group with a live link, and old pictures from its visits, stay. The person record takes such a link back on its next
    pass when the group has no label, so the label is what lasts.
- Finding (third review round): with exact times, the receipts themselves would log when somebody stood at the camera.
  - Fix: days only, and the expiry works in whole days, so its own run time says nothing.
- Finding (Orion): the delete can remove more than the confirm step counted, and the page did not say so.
  - Fix: it now says how many more sightings went than the count she saw.
- Finding (Orion, second review): on the laptop the guards for named people can never apply, and the report did not say so.
  - Fix: said at the top, under Risks, in the README and beside the query. No behavior changed.
- Finding (Orion, third review): the read grant had no owner or day, a delete that died part way had no list, and three counts were
  not written down as unknown.
  - Fix: the two sections "After the merge" and "Known unknowns". No code changed.
- Finding (third review round): an outage of orion-vision-host would write 288 receipts a day.
  - Fix: after a refusal the expiry waits an hour.

## Restart required

```text
orion-vision-host, then orion-sql-writer, then orion-hub. Each needs Juniper's yes. The pull applies the table and the rights first.
```

## After the merge

One session does all of this on the day of the deploy, right after Juniper's yes to it. Until step 2 is done, Orion cannot read a receipt.

1. Deploy: orion-vision-host, then orion-sql-writer, then orion-hub. Check that `to_regclass('public.vision_saved_delete_receipt')` is not NULL.
2. Orion's read grant, same hour, under Juniper's standing yes (2026-12-23):
   `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_saved_delete_receipt.sql`,
   then `python3 scripts/check_orion_readonly_blind_live.py`. Read one receipt as `orion_readonly` to prove it, and tell Orion on the PR.
3. The first live delete: one picture Juniper picks. Check that the file and the row are gone and the receipt says `done`.
4. Run the "unfinished deletes" query below. After that, run it whenever a Delete gave no answer. It should list nothing.

Unfinished deletes: files may be gone, the rows are still there, and no later delete of the same thing finished. The fix is
to press Delete again. It can still list something that was since deleted another way (one picture, then its whole group).

```sql
SELECT r.started_at, r.asked_by, r.scope, r.target_id, r.status, r.error FROM vision_saved_delete_receipt r
WHERE r.status <> 'done' AND r.started_at < now() - interval '10 minutes'
  AND NOT EXISTS (SELECT 1 FROM vision_saved_delete_receipt d WHERE d.scope = r.scope AND d.target_id = r.target_id
                  AND d.status = 'done' AND d.started_at > r.started_at)
ORDER BY r.started_at;
```

## Known unknowns (2026-12-24)

`orion_readonly` may not read the tables behind the first two. No wider login was used to get around that.

- **The largest group's picture count: unknown.** It sets how long a delete of that whole group holds up the camera reader. Hub's
  confirm step shows the count for the chosen person before anything goes. The most visits any person group has is 140 (walkway).
  That is visits, not pictures.
  `SELECT individual_id, count(*) FROM vision_crop_observation WHERE label = 'person' AND individual_id IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 1`
- **Live "this is them" examples on laptop pictures: unknown, expected 0.** Every example starts from a card, and the laptop opens none.
  `SELECT count(*) FROM vision_person_exemplar e JOIN vision_crop_observation c USING (crop_id) WHERE c.stream_id = 'carbon' AND e.polarity = 1 AND e.revoked_at IS NULL`
- **Unnamed individuals the prune guard keeps past 90 days: 0 today.** None of the 7,497 unnamed ones was last seen that long ago.
  The oldest was last seen 2026-10-15, so the guard cannot keep one before 2027-01-13. From then on this is the most it can be keeping:
  `SELECT count(*) FROM vision_individual WHERE label IS NULL AND last_seen_at < now() - interval '90 days'`

## Risks / concerns

- Severity: high. Deleting is for good. Mitigation: a confirm step with a fresh count, files checked against every other
  row, and nothing reported before it is confirmed.
- Severity: medium. The expiry needs no click. Mitigation: laptop only; a typo in the setting deletes nothing;
  `VISION_UNNAMED_PERSON_EXPIRY_DAYS=` switches it off (needs a restart).
- Severity: medium. The "named" guards spare nothing on the laptop camera: 0 of its 134 person groups have a name (2026-12-24)
  and none can get one while `asks: false` stands in `config/vision_zones.yaml`. They only matter if a camera with cards is added
  to the setting. To keep Juniper's laptop pictures, there would first have to be a way to name someone there.
- Severity: low. The body map does not show the receipt table: it lists a Postgres table only when a bus message is stored in it
  directly. Orion reads the receipts with SQL, once step 2 under "After the merge" is done.
- Severity: medium. The camera reader waits while a delete runs, up to minutes for a person with thousands of pictures. Every
  person picture is still saved and gets sorted afterwards. Motion stories lose their own pictures when it takes over about
  a minute: they copy camera frames that live about 60 seconds, and that copying waits too. How long the largest live group
  takes: not measured.
- Severity: medium. A delete can remove more than the confirm step counted, when a new picture was sorted into that person in
  between. The page then says how many more went.
- Severity: low. A row whose file was already removed, after a crash part way, shows a missing picture until Delete is pressed again.
  Nothing sweeps for these by itself. The page says so when the delete fails, and the receipt stays at `started` or `not_done`:
  the query under "After the merge" lists them.
- Severity: medium. Nothing limits pictures of people from the other cameras. They stay until Juniper deletes them by hand or
  adds a camera to the setting. She chose this on 2026-12-23 (issue #5753). The folder of all crop pictures held 224,010 files,
  946 MB, on 2026-12-24; the disk has 295 GB free. So privacy is the reason to limit it, not space.
- Severity: low. Receipts are never removed. They hold ids, counts and days.
- Severity: low. A frame kept from a moment with two people goes when either of them is deleted.
- Severity: low. Unnamed individuals with an unsorted old crop now stay in the matcher past 90 days. Today: 0 (see Known unknowns).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5838
