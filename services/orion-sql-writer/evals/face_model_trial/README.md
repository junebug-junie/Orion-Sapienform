# Face model trial

Which clue lets Orion name a known person without naming strangers? Design:
[face teaches body](../../../../docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md).

1. `export.py <bundle>`: labelled crops and stored vectors from the live database (read only).
2. `embed.py <bundle> <adaface dir>`: AdaFace vectors for the saved face pictures (CPU, offline). It runs the camera host's own code
   (`services/orion-vision-host/app/adaface_shadow.py`), so it needs the orion-vision-host image.
3. `open_set.py <bundle>`: the score. Offline.

The bundle holds face vectors and picture paths of real people. Keep it on the host. Never commit it.

## On live rows, with real strangers

Works once the camera host has stored AdaFace vectors. **The clock:** a day counts for a camera when AdaFace looked at at least 90% of its
person crops that day. `export.py --live` prints the days per camera ("clock"), and in "coverage" the crops looked at, failed and skipped because it was off.
Score a camera after 14 counted days.

**Who and when:** nothing runs this by itself. The coding session that deploys it runs the export once a week and posts the clock on the pull request.

**How it ends:** 28 calendar days after the first look, whatever the clock says. Then the result is posted per camera: "has a bar", or "too few strangers"
with the count. If no camera has a bar, step 1 ends as "not enough data". The rows stay, no name is ever spoken from them, and step 2 does not start on
these numbers. The export prints `ends_on` and `past_end`. Orion can see the end without anyone running it, once the read grant is applied:

```sql
SELECT min(observed_at) AS first_look, min(observed_at) + interval '28 days' AS ends, now() >= min(observed_at) + interval '28 days' AS past_end
FROM vision_crop_observation WHERE adaface_model_id IS NOT NULL;
```

`past_end` true and no outcome on pull request #5835 means the end was missed. The weekly post holds the clock, `run_ms_mean_last_100`, `run_ms_max`,
`releases` and `counting_since`. Running longer is then a new decision for Juniper, not an automatic extension.

**What to expect, measured before the deploy** (2026-12-23, person boxes of the last 7 days, the looser finder on their saved 160-pixel copies):

| Camera | Person boxes | Saved copies | Face found by today's filter | By AdaFace's finder | Of those, 40 px or more |
|---|---|---|---|---|---|
| Walkway | 260 | 170 | 0 | 13 (6 with 0.9 or more confidence) | 0 |
| Doorbell | 293 | 63 | 14 | 17 (12) | 13 |
| Office | 14 | 6 | 3 | 3 (0) | 3 |

The full-size frame may find more. Some of the walkway ones are likely not faces: 5 of the 13 would be under 20 px in the frame. At this rate the walkway
gives about 20 faces a week, most of them small. A 1% bar needs at least 100 strangers. So 14 days will not give the walkway a bar, and the walkway stays silent.

1. `export.py <bundle> --live`: every crop AdaFace looked at that has a face vector of either model. It also prints, per camera and day,
   how many person crops there were, how many AdaFace looked at, and how many faces each model found. Strangers are groups with no
   label where no label speaks about any of their pictures.
2. `embed.py <bundle> <adaface dir>`: optional. Writes `ada_saved.npz`, the same faces from their saved 160-pixel copies, so the
   score can print the gap in quality length between the two.
3. `open_set.py <bundle> --live [--face-px LO HI] [--top N] [--json out.json]`: per camera, each with its own bar. To compare the
   clues, read the "same crops" lines: every clue saw the same pictures there. "All it can read" and the unread counts show coverage. It also lists the
   best-scoring unnamed groups. Juniper looks at those before any bar is used. The ones she names join the albums: export
   again and keep both outputs. The JSON holds counts only, no group ids.

Person crops are not pruned (`VISION_CROP_RETENTION_KEEP_LABELS=person`), so 14 days of rows are there after 14 days.

## Small faces

`small_faces.py <bundle> <adaface dir> [--json out.json]`: does enlarging a small face help? Result of 2026-12-24 in
[results/2026-12-24-small-faces.json](results/2026-12-24-small-faces.json), read in
[the design](../../../../docs/superpowers/specs/2026-12-24-recognize-anyone-one-push-design.md). About 25 minutes on 12 cores.

## Few and small faces

`few_small_faces.py <faces.jsonl> [--json out.json]`: how often is a name wrong when a visit has only one or two small faces? It runs the live rule
(`app/vision_belief.decide`) on every labelled face, with that day's pictures left out of the album. The file comes from the live database, read only:

```sql
copy (select row_to_json(t) from (select c.crop_id, c.stream_id, c.observed_at, c.adaface_embedding v, c.adaface_face_px px, c.adaface_face_prob prob,
  split_part(c.adaface_model_id, ':', 2) recipe,
  (select json_agg(json_build_array(e.person_label, e.polarity, e.source, coalesce(e.source = 'cluster_label' and c.observed_at > i.labeled_at, false)))
   from vision_person_exemplar e left join vision_individual i on i.individual_id = c.individual_id
   where e.crop_id = c.crop_id and e.revoked_at is null) ex
  from vision_crop_observation c where c.adaface_embedding is not null) t) to stdout;
```

Result of 2026-12-30, live pictures (not saved copies), cameras other than the laptop. "One face": each picture alone. "Visit": as it was.

| | Tried | v1 right | v1 wrong | v2 right | v2 wrong |
|---|---|---|---|---|---|
| One face under 60 px | 30 | 1 | 3 | 0 | 0 |
| One face of 60 px or more | 9 | 5 | 0 | 5 | 0 |
| Visit, one or two faces under 60 px | 10 | 0 | 3 | 0 | 0 |
| Visit, three faces or more, or a big one | 7 | 2 | 0 | 2 | 0 |

The laptop does not change (26 of 29 visits right, 0 wrong). Left out of the table: four visits with only enlarged small faces (no name in either),
and saved copies, where 1 of 56 visits with one face of 60 px or more got a wrong name in both. No sitting picks those and no camera speaks from them. Few visits and few people: enough to refuse small lone faces, not enough to
say what the wrong-name rate is. That is what the sitting measures. Counts: [v1](results/2026-12-30-few-small-faces-v1.json) (`--few 0`), [v2](results/2026-12-30-few-small-faces-v2.json).

## Result, 2026-12-23 re-run (117 visits every clue could read, 16 people)

`open_set.py` also prints where the labelled visits went, per camera: of 1,305, today's filter found no face in 1,143, 43 had a face
but no saved picture (the host saves one per camera every 10 seconds), and AdaFace could not read 2.

Bar set to let 5% of strangers through, each person scored with a bar set without them. The live system had already grouped
103 of the 1,071 true pairs, using facenet and the body picture. Leaving them out is unfair to those two. Keeping them is unfair to AdaFace.

| Clue | Named right, grouped pairs left out | Named right, all pairs | Named wrong | Strangers given a name |
|---|---|---|---|---|
| Face model running now (facenet) | 14 of 103 | 30 of 110 | 4 / 4 | 6 of 117 |
| AdaFace | 69 of 103 | 79 of 110 | 1 / 1 | 9 of 117 |
| Body vector (SigLIP) | 10 of 103 | 25 of 110 | 5 / 3 | 5 of 117 |

**The total hides the walkway.** 7 of AdaFace's 9 named strangers are there, out of 38 (18%). The doorbell has 1 of 65 and the office 1 of 14.
With the bar at 1%, AdaFace names 40 of 103 or 49 of 110, and 1 stranger. Every count per camera and clue, with no names, is in
[results/2026-12-23-rerun.json](results/2026-12-23-rerun.json).

[results/2026-12-23.json](results/2026-12-23.json) is the first run, exported before `export.py` dropped pictures Juniper had refused and
read her "Is this X?" answers. On that data `--weighted` (average by vector length) was no better than the plain average: 65 of 102 or 74 of
109, against 68 and 77. It was not repeated.

`qual` in `ada.npz` is measured on the saved 160-pixel copies. The live column uses the full-size frame, so no quality band carries over.

Four people hold 92 of the 117 visits. The strangers are named people hidden in turn, not real passers-by.
