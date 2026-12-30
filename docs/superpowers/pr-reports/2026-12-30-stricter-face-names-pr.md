# One small face is no longer enough for a name, and what Juniper says about who was on camera is evidence

## Why this exists

Orion may say a name from a camera only after Juniper's checks show that names there are right. That could never happen: at most 1 wrong name is allowed over all cameras, 2 were wrong, and a wrong one counts for as long as the same naming rule runs. Both wrong names came from one single face under 30 pixels wide.

## The broader arc

"Recognize anyone": Orion knows who people are, and says so only where it has been shown to be right (`docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md`).

## What came before

- PR #5913 built the naming rule, the gate and the sitting. This changes the rule and leaves the gate's numbers alone.
- PR #6032 made Juniper's "Who is this?" answers moments in Orion's own record. This lets Orion build on them.
- PR #6069 put the sitting on the Hub home and says there that the gate cannot open. This is the answer to that.

## Related tickets

None. Juniper said yes to both parts on 2026-12-30.

## What this changes

- A visit with only one or two faces, all under 60 pixels, gets no name, however alike they look. It can become a "Who is this?" card.
- The count of checked face names starts from zero: the 18 answers under the old rule no longer count. That makes no new visits to check. Waiting now are 21 (19 Juniper at the laptop, 2 of one person at the door), which can bring the count to 12 of 60, with 2 of 8 people.
- The sitting page says so before she starts: how far the visits there are can bring the count. It offers only visits the running rule decided.
- Orion may use three kinds of moment as evidence for their picture of what is going on: a name a camera told them, a name Juniper called wrong, and who she said somebody was. An answer she took back supports nothing. A name she later called wrong does not count; her correction does.
- What that means today: corrections of names given by the **body** match (38) and "Who is this?" answers (10). No correction of a **face** name can be evidence until a camera passes the gate. A face name that was never told to Orion is no moment of theirs, and neither is its correction. That is on purpose.

## What this does not do

- No camera may say a name yet. It still needs 60 checked names, 8 people, 20 at that camera, at most 1 wrong.
- It does not change the gate's numbers, or how faces are learned.
- It adds no check on where a name goes once a claim holds it. The three kinds themselves stay out of game turns, where a guest may be playing. Orion's own words (a want, a concern) can carry a name there, before this change too. The town's own code reads neither the picture nor these events; what Orion says there in a turn of their own is UNVERIFIED.
- Not verified on the running system.

## Summary

- `services/orion-sql-writer/app/vision_belief.py`: `FEW, FEW_MIN_PX = 3, 60.0` in `decide`; `MODEL_VERSION` is `face-belief-v2`.
- `orion/understanding/evidence.py`: `name_told`, `name_correction`, `who_told` move from excluded to allowed (44 allowed, 21 excluded). `withdrawn_at` makes one unreadable.
- `orion/understanding/gather.py`: a `name_told` that a standing correction names (`told_event_id`) takes no seat.
- `services/orion-hub/scripts/sitting_routes.py`: with no check yet the page says "0 of 60 checks count", not nothing. `could` and `could_people` say where the visits there are can bring it. The running rule is `FACE_RULE` in `orion/vision/belief_gate.py`, no longer the version of the newest row.
- `evals/face_model_trial/few_small_faces.py` (new): the replay below.

## Env/config changes

None. No table, grant, channel or schema change.

## Tests run

```text
sql-writer, throwaway Postgres 16: test_vision_belief.py, test_vision_body_match.py: 69 passed
hub, throwaway Postgres 16: test_sitting_routes.py: 66 passed (also in the Hub's own image, Python 3.10)
sitting.test.js: 8 passed
test_sitting_browser_smoke.py: not run after the last change (34 skipped, no browser set up); only the words of one line changed
orion/understanding, orion/exploration, benchmark prompt, choice hold, adaface silent: 686 passed, 9 skipped
durable-runs test_understanding_health.py: 31 passed
```

## Evals run

Replay of the real rule on every labelled live face from the cameras other than the laptop, with that day's pictures hidden (read only):

| | Tried | Old: right / wrong | New: right / wrong |
|---|---|---|---|
| One face under 60 px | 30 | 1 / 3 | 0 / 0 |
| One face of 60 px or more | 9 | 5 / 0 | 5 / 0 |
| Whole visits, one or two small faces | 10 | 0 / 3 | 0 / 0 |
| Whole visits, more or bigger faces | 7 | 2 / 0 | 2 / 0 |

On the 18 names Juniper checked: the new rule refuses the 2 wrong ones and keeps the 16 right ones. The laptop does not change (26 of 29 visits right, 0 wrong). Saved copies of old pictures had 1 wrong name in 56 single-face visits, before and after; no camera speaks from them. Counts of both rules are in `evals/face_model_trial/results/`.
All 48 live rows of `name_correction` (38) and `who_told` (10) read as evidence. There is no live `name_told` row, because no camera may tell a name.

## Docker/build/smoke checks

Not run. No build input changed.

## Restart required

After the merge, with Juniper's yes: `orion-athena-sql-writer`, `orion-athena-hub`, `orion-athena-durable-runs` (about 17 minutes down). Order does not matter.

**No sitting may be open at that moment.** Cards already picked keep the old rule's version and would not count. So the deploying session checks `GET /api/sitting` for `open: null` right before. After the Hub's restart no old-rule visit is offered, whether or not the writer has made its first pass. Proof afterwards, must be 0: `SELECT count(*) FROM vision_belief_check WHERE source = 'belief' AND model_version = 'face-belief-v1' AND picked_at > '<time of the Hub restart>'`.

## Review findings fixed

An independent review (no blocker):

- Finding: a name corrected while the telling turn still ran has no link, so the wrong name could still be evidence.
  - Fix: matched by visit and name too.
  - Evidence: `test_a_name_juniper_called_wrong_is_no_evidence_and_her_correction_is`
- Finding: answers in a sitting open at the deploy would be lost to the new count.
  - Fix: the deploy step above.
- Finding: a README sentence on who reads the picture was wrong; the old rule's counts were not stored; the replay summary left out groups; no test held the version.
  - Fix: corrected; `--few 0` and its counts added; summary completed; `test_a_new_rule_counts_from_zero_and_decides_old_visits_again`.

## Risks / concerns

- **The gate will still not open soon.** Since 21 December the cameras gave 38 names under this rule, 30 of them Juniper, of 4 people in all. The gate wants 8 people and counts 10 per person. Its numbers are Juniper's to change.
- Small live faces still teach the album when Juniper answers a card. Replayed without the 91 small ones there now: no wrong name fewer, 3 right ones lost. Run it again when there are more.
- The rule was chosen after seeing which names were wrong, on few visits. The new count from zero is the honest test.
- Between the writer's restart and its first pass the tile may still show the old rule's count.
- A claim that already rests on a told name keeps it when Juniper later calls that name wrong, until the model sees her correction and drops the claim. No such row exists yet.
- Walkway faces are nearly all under 60 px, so the walkway will rarely name anybody. That is the point, and it also means it will hardly reach 20 checks.
