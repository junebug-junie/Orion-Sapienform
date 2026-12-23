# Face model trial

Which clue lets Orion name a known person without naming strangers? Design:
[face teaches body](../../../../docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md).

1. `export.py <bundle>`: labelled crops and stored vectors from the live database (read only).
2. `embed.py <bundle> <adaface dir>`: AdaFace vectors for the saved face pictures (CPU, offline).
3. `open_set.py <bundle>`: the score. Offline.

The bundle holds face vectors and picture paths of real people. Keep it on the host. Never commit it.

## Result, 2026-12-23 (116 visits every clue could read, 16 people)

`open_set.py` also prints where the labelled visits went, per camera: of 1,298, today's filter found no face in 1,137, 43 had a face
but no saved picture (the host saves one per camera every 10 seconds), and AdaFace could not read 2. With `--weighted` (average by vector length) AdaFace
names 65 of 102 or 74 of 109, no better than the plain average below.

Bar set to let 5% of strangers through, each person scored with a bar set without them. The live system had already grouped
98 of the 1,051 true pairs, using facenet and the body picture. Leaving them out is unfair to those two. Keeping them is unfair to AdaFace.

| Clue | Named right, grouped pairs left out | Named right, all pairs | Strangers given a name |
|---|---|---|---|
| Face model running now (facenet) | 19 of 102 | 41 of 109 | 6 of 116 |
| AdaFace | 68 of 102 | 77 of 109 | 9 of 116 |
| Body vector (SigLIP) | 12 of 102 | 27 of 109 | 5 of 116 |

**The total hides the walkway.** 7 of AdaFace's 9 named strangers are there, out of 38 (18%). The doorbell has 1 of 64 and the office 1 of 14.
With the bar at 1%, AdaFace names 40 of 102 or 49 of 109, and 1 stranger. Every count per camera and clue, with no names, is in
[results/2026-12-23.json](results/2026-12-23.json).

`qual` in `ada.npz` is measured on the saved 160-pixel copies. The live column will use the full-size frame, so no quality band carries over.

Four people hold 91 of the 116 visits. The strangers are named people hidden in turn, not real passers-by. This bundle was
exported before `export.py` learned to drop pictures Juniper had refused.
