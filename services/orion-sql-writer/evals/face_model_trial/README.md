# Face model trial

Which clue lets Orion name a known person without naming strangers? Design:
[face teaches body](../../../../docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md).

1. `export.py <bundle>`: labelled crops and stored vectors from the live database (read only).
2. `embed.py <bundle> <adaface dir>`: AdaFace vectors for the saved face pictures (CPU, offline).
3. `open_set.py <bundle>`: the score. Offline.

The bundle holds face vectors and picture paths of real people. Keep it on the host. Never commit it.

## Result, 2026-12-23 (116 visits with a face, 16 people; 102 visits have a true match on another day)

Bar set to let 5% of strangers through, each person scored with a bar set without them:

| Clue | Right person first | Named right | Named wrong | Strangers given a name |
|---|---|---|---|---|
| Face model running now (facenet) | 52 of 102 | 19 | 2 | 6 of 116 |
| AdaFace | 86 of 102 | 68 | 1 | 9 of 116 |
| Body vector (SigLIP) | 66 of 102 | 12 | 4 | 5 of 116 |

Four people hold 91 of the 116 visits. The strangers are named people hidden in turn, not real passers-by.
