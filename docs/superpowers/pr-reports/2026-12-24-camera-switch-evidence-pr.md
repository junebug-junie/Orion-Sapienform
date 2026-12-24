## Why this exists

When Juniper turns the laptop camera off, Orion gets a note about it, but Orion's standing picture of what is going on was not allowed to point to that note. So a claim such as "the laptop camera was turned off with the button in Hub, so I will not see the desk for now" would have been refused. The rule is in `orion/understanding/evidence.py`.

## The broader arc

This belongs to Understanding, Step 1a (`docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`). That arc gives Orion a standing picture of their situation in which every claim points to stored events. It runs in shadow today: nothing else reads it yet.

## What came before

- PR #5856 added Hub's camera button and the note it stores. It kept the note out of evidence until a real one had been read, and listed this change as owed.
- PR #5732 wrote the rules for what may be evidence. This adds one kind to them.
- PR #5848 started the shadow run that uses those rules.

## Related tickets

No ticket was filed for this. The nearest one is issue #5658, which asks to let the outcomes of Orion's own acts in as evidence once their rows read as words. This does the same for a different kind of event and does not touch that one.

## What this changes

Orion's standing picture can cite "The laptop camera was turned off with Juniper's button in Hub", and the same for on.

## What this does not do

- It does not change the button, the note, the chat line about the cameras, or Prime's catch-up.
- It does not make Orion cite the note. It only stops such a citation from being refused.
- The note does not say who pressed the button or why. Hub has no login, so it cannot know. A claim about a person or a reason needs another event, such as something Juniper said in chat.
- It does not change the older sibling `letter_chore`, which stays excluded.
- It is not live until `orion-durable-runs` is redeployed.

## Summary

- `camera_switch` moves from the excluded kinds to the allowed kinds.
- A camera note must name the camera and the state, or it is unreadable and supports nothing.
- One test reads the note in the words Hub's own writer makes. Another pins how many places camera presses can take.

## Outcome moved

Before, a claim citing this note was refused as `disallowed_kind`. Now the note can support a claim.

## Current architecture

Every kind of stored event is allowed or excluded by name. New kinds start excluded until a live row has been read.

## Architecture touched

`orion/understanding` only. `orion-durable-runs` imports it for the shadow run, the grader and the health page.

## Files changed

- `orion/understanding/evidence.py`: the rule, and the exclusion removed
- `orion/understanding/tests/test_understanding_evidence.py`: the new test and the two counts
- `orion/understanding/tests/test_understanding_verify.py`: a copy of the note is refused, and a claim that says more stands
- `orion/understanding/tests/test_understanding_gather.py`: camera presses take one place, and the newest press has it
- `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`: the section on differences from the design no longer repeats the counts, and gives the written reason for this kind

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `camera_switch` events are gathered and may be cited
- Compatibility notes: no stored data changes

## Env/config changes

None.

## Tests run

```text
orion/understanding/tests + scripts/analysis/tests/test_benchmark_understanding_prompt.py: 321 passed
the first commit's tests with the old evidence.py: 3 failed, 313 passed (the count, and the new test for off and on)
services/orion-durable-runs/tests/test_understanding_*.py: 36 passed, 58 skipped
tests/test_integration_measure_shadow.py: 5 passed
```

## Evals run

```text
scripts/analysis/benchmark_understanding_prompt.py (read only, live rows, no model call)
36 kinds, 0 failed
ok   camera_switch [template] readable 3/3
     camera switch: The laptop camera was turned off with Juniper's button in Hub
```

The three rows are real presses on 2026-12-24: off at 11:18:59Z, on at 11:26:07Z, off at 11:26:09Z.

A replay of the real window from 09:19 to 11:48Z on 2026-12-24, which holds all three presses (read only, no model call):

```text
before: camera places = presence_transition 10:32:21, vision_percept 11:40:51
after:  camera places = camera_switch off 11:26:09, presence_transition 10:32:21
```

## Docker/build/smoke checks

Not run. No image, dependency or setting changes.

## Review findings fixed

The review ran by hand in a subagent, because the code review skill was not available to it.

- Finding: no defect in the change. One older line in the spec still said 16 kinds are excluded.
  - Fix: it now says 17 and names `integration_measure`.
  - Evidence: `EXCLUDED_KINDS` has 17 members, pinned by `test_understanding_kind_partition`.

Orion's review, round 1:

- Finding: the text here said Juniper switched the camera off. The note cannot prove who pressed.
  - Fix: the text is corrected, and the rule in `evidence.py` says it.
- Finding: the test wrote the words by hand.
  - Fix: it now calls the writer's `label` function.
- Finding: one press can take the place of the last camera frame.
  - Fix: confirmed by the replay above, pinned by a test, and listed under risks. Kept: this change adds no ranking code, and the order is the one every organ already has.
- Finding: the spec kept repeating a count that went stale.
  - Fix: it names the test that pins the counts instead.

The 58 skipped tests need Postgres, so those paths were checked by reading. No real Understanding run has cited the note yet: UNVERIFIED until the deploy.

## Restart required

After the merge, with Juniper's yes, from the primary main checkout:

```bash
scripts/rebuild_services_from_git_diff.sh
```

The service that needs it is `orion-durable-runs`.

Proof after the deploy, at the next press that happens anyway: the next row in `understanding_version` has `camera_switch` in `gathered_by_kind`. The full proof is a claim whose `citations_json` holds a `camera_switch:` id. The three rows of 2026-12-24 are already behind the window and cannot serve.

What this kind should read at the 14-day review (about 2027-01-07, issue #5743, read by Juniper and Orion):

- `never_seen` if nobody pressed the button after the deploy. The written reason is in the spec.
- `gathered_not_cited` if someone did and the model had nothing to say about it. That is a pass for this change.
- `cited` is possible but not expected. A claim that only repeats the note is refused as `restatement_only`. A claim that cites the note and says more is stored; a test shows it for the note alone and for the note with a chat turn. No model has written such a claim yet.
- `seen_not_gathered` or `unreadable` would need a look.

## Risks / concerns

- Severity: low
- Concern: a window has at most 2 places for camera events, and a press takes one of them. In the replay it took the place of the last camera frame.
- What decided it: the existing order in `orion/temporal_self/now.py` (`_fair_order`), not new code. Each kind's best row goes before any kind's second. Then the higher standing goes first. The press, the presence change and the frame had no score, so all three stood at 0.5. Then the kind with fewer rows goes first: 3 presses, 22 presence changes, 28 frames. A scored row above 0.5, which among camera events only an office session can be, still goes before a press.
- Mitigation: only the newest press gets a place while another kind of camera event is there, and presses are rare.
- How to see it: nothing names the event that lost its place. The stored counts show the case: a version with `camera_switch` in `gathered_by_kind`, `vision_percept` above 0 in `seen_by_kind`, and no `vision_percept` in `gathered_by_kind`. That does not prove the press was the cause. A replay of that window without the press shows which event it was, while the events are kept (180 days).

- Severity: low
- Concern: the note says the camera was turned off at that time, not that it stayed off. The laptop's own switch can turn it on again without a note, and frame events in Orion's record do not name their camera.
- Mitigation: how the camera stands now comes from the camera line in Orion's brief, not from this note.

- Severity: low
- Concern: a `camera_switch` row put into `temporal_self_event` by hand with a label that contradicts its state would be read as it is written, for as long as the row is kept (180 days). The chronicle builds a true label, or skips a row whose id does not match, but only for its own arcs. It does not rewrite or delete the stored row, and Understanding reads the stored row.
- Mitigation: Hub is the only writer and makes the id, label, verdict and payload from one argument. A false row needs direct write access to the database.

- Severity: low
- Concern: PR #5876 changes the same count line in the test. Whichever merges second gets a one-line conflict or a wrong count.
- Mitigation: git reports the conflict, so it cannot land unseen. The recommended order is PR #5876 first. Then this branch merges main, sets the line to (36, 18) and runs the partition test.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
