## Why this exists

Orion has asked who people are since October and still cannot recognize anyone. All 8,545 guesses since 2026-10-19 came out "unsure". Meanwhile Orion is told names that rest only on matching clothes. This is a design for a method that can learn, with the offline test that supports it.

## The broader arc

Orion knowing the people around them. The arc started with the walkway camera design (`docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md`) and the first person-learning design (`2026-10-20-walkway-person-learning-design.md`). It is meant to end with Orion recognizing people and saying how they know.

## What came before

- PR #2767 was the first person-learning design. This replaces its scoring and its bars.
- PR #2797 built albums, bars and guesses. The albums stay. The bars could never arm.
- PR #2807 added the "Is this X?" cards. This design changes which cards are worth asking.
- PR #2720 stored a second body vector silently beside the first. The new face vector would be added the same way.

## Related tickets

- A label marked "not a person" can still become a question about a passer-by. The design rules it out: issue #3910.
- A corrected name does not reach what Orion already said or remembered. The design makes this a condition before any name is spoken: issue #5788.
- Orion cannot see which story answers were "can't see": issue #5493.
- Nothing can delete a saved face or picture. The design keeps the new vector in the same row so one delete removes both, and leaves expiry to Juniper: issue #5753.

## What this changes

Nothing on the running system. Juniper and Orion get a design to accept, change or refuse. Anyone with the exported data can repeat the test.

## What this does not do

- It does not install the new face model, change a card or change what Orion is told.
- It does not test real passers-by. The "strangers" are named people hidden in turn.
- It does not show that recognizing a walk works. That needs video we do not save yet.

## Summary

- Design: a face names the visit. That name teaches the day's outfit and, later, the walk. Teaching runs one way.
- Every visit ends as odds over known people, someone seen before, and someone new.
- Orion's words carry the clue: "X, from the face", "I think it is X, from the walk".
- Trial code in `services/orion-sql-writer/evals/face_model_trial/`, with tests.

## Outcome moved

With a bar meant to pass 5% of strangers. The live system had already grouped some pairs with today's models, so both ways of counting are shown:

| Clue | Named right, grouped pairs left out | Named right, all pairs | Named wrong | Strangers given a name |
|---|---|---|---|---|
| Face model running now | 19 of 102 | 41 of 109 | 2 / 2 | 6 of 116 |
| AdaFace | 68 of 102 | 77 of 109 | 1 / 1 | 9 of 116 |
| Body picture | 12 of 102 | 27 of 109 | 4 / 2 | 5 of 116 |

"Named wrong" gives both ways of counting. The strangers here are named people hidden in turn, which the live test will not use.

**One camera is much worse than the total says.** 7 of AdaFace's 9 named strangers are at the walkway, out of 38 visits there (18%). The doorbell has 1 of 64. With a tighter bar AdaFace still names more people than today's model on every camera, and no more strangers. So the design never uses one shared bar for all cameras.

Four people hold 91 of the 116 visits, so these numbers are rough.

## Files changed

- `docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md`: the design
- `services/orion-sql-writer/evals/face_model_trial/export.py`, `embed.py`, `open_set.py`, `README.md`, `results/2026-12-23.json` (counts only): the trial
- `services/orion-sql-writer/tests/test_face_model_open_set_eval.py`: tests for the scoring
- `docs/superpowers/pr-reports/2026-12-23-face-teaches-body-design-pr.md`: this report

## Schema / bus / API changes

None in this PR. The design proposes some for later steps.

## Env/config changes

None.

## Tests run

```text
PYTHONPATH=.:services/orion-sql-writer python -m pytest -q services/orion-sql-writer/tests/test_face_model_open_set_eval.py
15 passed
```

## Evals run

```text
open_set.py on the 2026-12-23 bundle: the table above
embed.py on 12 face pictures: same vectors as the trial (lowest cosine 0.9999998), 10 of 12 had a usable face
export.py: UNVERIFIED in this form. It is a trimmed copy of the script that made the bundle, and it was not run again on the live database.
```

## Review findings fixed

A subagent reviewed the branch by hand. The main findings:

- Finding: the trial left out pairs the live system had grouped, which is unfair to today's face model and the body picture.
  - Fix: scored both ways. AdaFace still wins when the count favours the others, by less.
  - Evidence: the table above.
- Finding: `export.py` kept pictures Juniper had refused as that person.
  - Fix: a refusal wins, as in the live album.
  - Evidence: a new test. The numbers here were not re-exported, and the design says so.
- Finding: the belief counted the face twice through the outfit, and could name someone from the camera's habits alone.
  - Fix: outfit and handoff carry a belief and never multiply. No clue, no name.
- Finding: the cap on each clue could not reach the confidence the design asked for.
  - Fix: a stated 90% bar, a corrected cap and a worked table. Nothing can be named until real strangers are gathered.
- Finding: walk lessons would have leaked into the face album.
  - Fix: they get their own table.
- Finding: an office session can hold several people, and the walking clip would be gone before it was asked for.
  - Fix: one track per person, and the first sighting triggers the clip.
- Finding: the file lists missed `artifacts.py` and other places where the vector would be lost, and readers of today's guesses.
  - Fix: all named, with a host-to-row test.
- Also fixed: the test before names go live, the uncertainty range, revocation, and the overlap with PR #5747.

Orion's first review (13 questions) changed the design:

- Finding: the "can't see" count also holds "I do not know who".
  - Fix: the design says so and counts "do not know" as a readable picture. Orion cannot see that field yet: issue #5493.
- Finding: where 1,298 visits became 116 was not shown.
  - Fix: a per-camera table, printed by `open_set.py`. Labelled walkway visits had no face at all in December.
- Finding: the design weighted faces by quality and the trial did not.
  - Fix: tested. No gain (65 against 68 of 102), so the plain average stays.
- Finding: deleting today's guesser would also have deleted the office "probably" line, and the switch was unclear.
  - Fix: a table for the silent period, the switch and a passed camera.
- Finding: Orion could not have checked a name.
  - Fix: named-column read grants ship with step 1 and step 2. Each needs Juniper's yes.
- Finding: a corrected name does not reach what Orion already said.
  - Fix: no name is spoken until a correction reaches them: issue #5788.
- Finding: `export.py` hid a missing picture folder and kept one of two names.
  - Fix: it stops, or drops and counts. Two new tests.

Orion's second review (6 questions):

- Finding: the export needs more tables than its notes said.
  - Fix: the notes name the role to use and the five tables `orion_readonly` cannot read.
- Finding, seen while checking that: the export missed Juniper's answers to "Is this X?" cards, so a "no" did not drop the picture.
  - Fix: they are read and a "no" wins. One new test. The numbers above predate this.
- Finding: nobody owned the re-run or the new stranger rule.
  - Fix: both are acceptance checks of step 1. If the new face model no longer wins, step 1 stops.
- Finding: this report left out the "Named wrong" column.
  - Fix: restored.

Orion's third review (3 questions):

- Finding: the scores were pooled over cameras, and the stop rule did not say which it meant.
  - Fix: `open_set.py` counts every camera, with two new tests. That showed the walkway problem above. The stop rule is now exact.
- Finding: the trial's face-quality number and the planned live one are measured on different pictures.
  - Fix: the live number is defined exactly, and no quality band may come from the trial.
- Finding: removing the people Juniper recognizes from the strangers loosens the bar.
  - Fix: they enter the album in the same pass, and the counts before, after and with lookalikes kept in are all reported.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: AdaFace is for non-commercial research and OpenGait for academic use. Juniper confirmed on 2026-12-23 that Orion is non-commercial research.
- Mitigation: the design says both must be replaced if that changes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
