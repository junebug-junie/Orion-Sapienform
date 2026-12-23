## Why this exists

A builder that joins Orion's memories into events could mix two stories into one, and the test that should catch that never tried it. Five questions about what counts as passing were open, and Juniper answered all five on 2026-12-23. This puts her answers into the test.

## The broader arc

The event graph design, `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`: memories that know what they were part of. The builder must pass a test on ten real stories before anything it makes is stored. If it fails twice, the design ends and no table is created.

## What came before

- PR #5777 merged the story test. It refused the steps that waited for Juniper's answers, and this takes those refusals out.
- PR #5764 fixed the wrong day on memory cards. It is part of the same design and does not depend on this.

## Related tickets

- Five choices about what passing the story test means were waiting for Juniper. She said yes to all five suggestions. Fixes #5796
- Orion cannot yet read the names behind their memory links, so they cannot fully check this work themselves. That needs Juniper's own yes and is not part of this: issue #5756.

## What this changes

Juniper can start on the ten stories after this merges, because no step waits for an answer any more. The test is also harder to pass: the builder is shown events from other stories and must leave them alone. On the two stories she groups herself first, she now also writes down the causes and meanings she sees. Orion sees no change yet.

## What this does not do

- It stores nothing in Orion's memory, adds no table, and changes no running service.
- It has not run on a real story or a real model. No score exists yet.
- It does not show how the builder does with Orion's whole memory. It is offered three events from other stories at most, and live it could be offered eight.

## Summary

- **An event made in the story that has none fails the test.** In the other stories, a detail Juniper left out that lands in an event is only reported.
- **Wrong times are only reported.**
- **Causes before drafts.** On the two "group first" stories Juniper writes down causes and meanings, or ticks that she sees none, before a draft is made. The result says how many causes only appeared after the draft, and how many of those the draft had. This decides nothing.
- **Events from other stories.** Each chat is offered up to 3 events that the same builder made from the tuning stories. Joining one counts as a blend, and so does a sentence that rests on a link of one. The limit is 0. Any other new link to one is a wrong link.
- **A builder changed after a pass** needs six new stories and has two tries. If both fail, the builder that passed stays.
- **One addition Juniper did not choose:** the tuning stories are offered other stories' events too, each from the tuning stories before it. A wrong join then shows before it costs one of the two held-out tries.

## Outcome moved

The ten stories are no longer blocked by open questions. No live number moved.

## Current architecture

The test offered the builder only earlier events of the same story. `OPEN_CHOICES` in `store.py` refused the first drafts, the lock and the held-out run while Juniper's answers were missing. After a pass, no further held-out run was possible.

## Architecture touched

Only `orion/memory/events/` and its one script. No service imports it.

## Files changed

- `orion/memory/events/build.py`: offers events from other stories, counts what was joined, and takes them out again before scoring
- `orion/memory/events/score.py`: the new row, the new counts, and the comparison of causes before and after a draft
- `orion/memory/events/store.py`: `OPEN_CHOICES` is gone, first causes are saved, and a pass closes a round
- `orion/memory/events/runner.py`: picks the other stories' events, and keeps them when a run is carried on
- `orion/memory/events/page.py`: the lines for causes and meanings on the first grouping page
- `orion/memory/events/evals/story_page_browser.py` and `orion/memory/events/tests/`: the checks
- `scripts/event_graph_story_test.py`: says plainly which stories wait for Juniper
- `orion/memory/README.md` and the spec: the same rules in words

## Schema / bus / API changes

- Added, removed, renamed: none in `orion/schemas`, nothing on the bus
- Compatibility notes: the private file of a first grouping has a new required field, `causes`. An older file would not load. None existed on 2026-12-23 at 19:05 UTC, because no story had been started.

## Env/config changes

None.

## Tests run

```text
pytest orion/memory/events      281 passed, 1 skipped (needs a test database)
pytest orion/memory             3766 passed, 56 skipped
```

## Evals run

```text
None on real stories. They start after this merges.
```

## Docker/build/smoke checks

```text
python -m orion.memory.events.evals.story_page_browser   16 of 16 ok (Chromium, phone width, invented stories)
```

## Review findings fixed

A subagent reviewed the first commit.

- Finding: a sentence that borrowed another story's cause was dropped and counted nowhere, so a builder that mixed two stories could pass.
  - Fix: it is counted as a blend.
  - Evidence: `test_a_sentence_that_takes_its_cause_from_another_story_fails_the_test`
- Finding: seven rules had no test.
  - Fix: each has one now. The last two are that a link the builder was only shown is not counted as its own, and that a joined event's other links follow it to its new name.
  - Evidence: `test_taking_an_outside_event_apart_keeps_this_story_and_skips_what_was_only_shown` fails when either of those two rules is switched off. The others are in `test_store_and_runner.py` and `test_page.py`.
- Finding: a first grouping saved before this change would not load.
  - Fix: none. No such file exists.

No second reviewer read the fixes.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
  - Concern: if a tuning story is about the same event as a held-out one, joining them is right, and the test would call it a blend.
  - Mitigation: the page asks Juniper to check this before she locks. Code cannot see it.
- Severity: low
  - Concern: the other stories' events are chosen to be tempting. Those that share a person or place with the chat come first, but with four tuning stories there may be none.
  - Mitigation: the result says how many were offered, not how tempting they were.
- Severity: low
  - Concern: the builder's hash does not see what `config/llm_profiles.yaml` or the server's `agent-defaults.json` say. A change there is another builder, and the check does not notice.
  - Mitigation: each report has its date, so the history of those files shows it.
- UNVERIFIED: the model seat's check under a real GPU lease. No real model has been run.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5834
