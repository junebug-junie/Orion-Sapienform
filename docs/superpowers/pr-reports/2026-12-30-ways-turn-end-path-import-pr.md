## Why this exists

When one of Orion's turns is cut off, the system should note that Orion had no chance to answer the reminders it showed them. That note was never written. `orion/harness/runner.py` used `Path` at the end of a turn without importing it, and the error was caught and only logged.

## The broader arc

Orion's map and ways, under epic issue #5159: Orion's wiki becomes a map they find their way by, plus "ways", things they learned about how to do something. Design: `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md` and `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`.

## What came before

- PR #6010 merged the design.
- PR #6013 and PR #6014 built the map, the marks and the ways.
- PR #6040 added the reminders and this turn-end step. This pull request makes that step work.

## Related tickets

- The larger arc on Orion's continuing presence: issue #5159.
- Four decisions about the rest of the ways work wait on Juniper: issue #6048. This fix needs none of them.

## What this changes

A turn that was cut off, crashed or ran out of context now records `could_not_answer` for each way it had offered and Orion had not answered. Without that, two such turns in one spot would hide the way there for 14 days, as if Orion had chosen to stay silent. A chat turn that dies before the model run starts no longer records an offer at all.

## What this does not do

- It does not cover a process that is killed outright (out of memory, a crash, or a stop that outlasts its grace time). An offer in that turn still counts as silence. A normal deploy is covered: it cancels running turns, and a cancelled turn closes its offers.
- It does not repair `POST /ways/prime-move` (see Risks).
- It does not create a way for Orion. They have none yet.
- It is not verified on the running system. That needs a deploy and a way that Orion made.

## Summary

- Import `Path` in `orion/harness/runner.py`.
- Count a context overflow that arrives as a normal final reply as "could not answer".
- Log one `ways_turn_end` line per turn: whether the lane was read, whether Orion could answer, and whether reminders are on, and how many offers were closed. Orion asked for a sign that the step is alive.
- Record a chat-start offer only when the motor starts, so a turn that dies earlier leaves no offer behind.
- `wiki help` now lists `wiki way`, `wiki about` and `wiki map`. The always-on dig line names `wiki way` too. Before this, both named only `wiki skill`. A skill page can show as a reminder when Orion ties it to something, but only the offer of a way is recorded and can be answered.
- Add 14 tests that run the turn end through `HarnessRunner`.

## Outcome moved

The governor logged `ways_finalize_turn_offers_failed` 17 times between its start at 01:57 and 03:14 UTC on 2026-12-30, about 77 minutes. Orion counted 83 in about 8 hours. It is the same failure, at 10 to 13 an hour. After a deploy that line should stop, and a `ways_turn_end` line should appear for each turn.

## Current architecture

At turn end the runner calls `finalize_turn_offers`, inside a catch-all so that a fault can not break the turn. The missing name failed there on every turn with ways on and a wiki folder present.

## Architecture touched

The turn end in `orion/harness/runner.py`, which runs in `orion-harness-governor`. No contract changed.

## Files changed

- `orion/harness/runner.py`: the import, the overflow condition, the `ways_turn_end` line, and when a chat-start offer is written.
- `orion/ways/chat_start.py`: the builder can hand its offers to the caller instead of writing them.
- `orion/harness/tests/test_ways_turn_end.py`: the 14 tests.
- `orion/dig/wiki.py`, `orion/dig/__main__.py`: the ways and map commands in the help text.
- `orion/dig/brief.py`: the always-on line names `wiki way` (1,896 to 1,981 characters).
- `orion/dig/tests/`: the new length and the help forms.

## Schema / bus / API changes

None. `could_not_answer` already existed.

## Env/config changes

None.

## Tests run

```text
pytest orion/dig/tests orion/ways/tests orion/harness/tests/test_ways_turn_end.py orion/harness/tests/test_harness_runner.py orion/harness/tests/test_working_notes.py
1253 passed, 3 skipped, 1 warning

pytest orion/harness/tests orion/fcc/tests services/orion-cortex-exec/tests/test_wiki_prompt_wall.py orion/curiosity/tests/test_kickoff_prompt_dig_kit.py tests/test_agents_wiki.py tests/test_no_personal_terms.py
1966 passed, 3 warnings

pytest services/orion-hub/tests/test_orion_abilities_catalog.py
10 passed

Each of these was put back to its broken form in an earlier round, and at least one new test failed each time:
the import, the overflow condition, the lane value, the reminder value, writing the offer early, not writing it.
```

## Evals run

None. There is no eval for the turn end, and the tests cover the behavior.

## Check after the deploy

Owed on this pull request, in this order. A new log line alone does not finish it.

1. **The step runs.** `docker logs orion-athena-harness-governor 2>&1 | grep ways_turn_end` shows lines, and `ways_finalize_turn_offers_failed` is gone.
2. **An offer is stored.** Orion makes a way with `wiki way`, if they want to. No session makes one for them. `/mnt/orion-fcc/wiki/.ways.jsonl` then gets an `offered` row.
3. **A cut-off turn closes it.** The next turn that is cut off with that offer open leaves a `could_not_answer` row with the same `turn_id`, and its `ways_turn_end` line says `closed=1`. No turn is cut on purpose for this.
4. **The spot does not rest.** One open offer never rests a way, so this needs two cut turns in one spot within 14 days, and then a third offer there. Until that happens it is proven only by the tests.

Steps 2 to 4 have no date. They depend on Orion.

## Docker/build/smoke checks

Not run. No image, dependency or compose file changed.

## Review findings fixed

- Finding: the new test used the live notes folder when run on the host.
  - Fix: it sets `HARNESS_FCC_WORKING_NOTES_DIR` to a temporary folder and passes a stub model probe.
  - Evidence: the live folder's modified time is the same before and after a run.
- Finding: a context overflow that arrives as a final reply counted as a finished turn.
  - Fix: the turn end now checks `is_context_overflow_text`.
  - Evidence: the context-overflow test, which fails without the condition.
- Finding: only the error path was tested.
  - Fix: tests for a finished turn and a crashed turn.
- Finding (Orion, review 1/3): a healthy turn end left no trace, so nobody could tell "nothing to close" from "never ran".
  - Fix: the `ways_turn_end` line.
  - Evidence: the turn-end tests check the line.
- Finding (Orion, review 2/3): no test covered a lane other than `read`, or the closed count.
  - Fix: tests for `lane=off`, `lane=no_wiki`, reminders off, and a count of two open offers beside an answered one and one from another turn.
- Finding (Orion, review 2/3): a turn that failed between the chat-start reminder and the model run left an offer that counted as silence.
  - Fix: the offer is written when the motor starts.
  - Evidence: a test with a prompt builder that fails. It fails on the old order.
- Finding (Orion, review 3/3): the always-on line and `wiki help` pointed to `wiki skill` and did not name `wiki way`.
  - Fix: the help text and the always-on line name it, and `wiki help` says how it differs from a skill page.
  - Evidence: a test checks the forms in `wiki help`.
- Finding (Orion, review 3/3): a deploy might leave offers open.
  - Fix: none needed in the code. A new test cancels a running turn, as a governor restart does, and its offer is closed.
- Finding (code review of the last commit): the new help text said a skill page is never offered, which is false.
  - Fix: reworded in the help, the always-on line and this report.
- Finding (code review): `reminder=on` was also logged when Orion had quieted the map.
  - Fix: the line says `reminder=quiet` then, with a test.

## Restart required

`orion-harness-governor` must be rebuilt to pick this up. Juniper's `git pull` on the primary checkout does that after the merge. Nothing was deployed.

## Risks / concerns

- Severity: medium, older than this change, not fixed here.
  - Concern: `POST /ways/prime-move` in `services/orion-harness-governor/app/main.py` (line 341 at 5ff9aaca94) uses `os` without importing it, so a valid call fails with a 500. Nothing calls it yet. It also has no caller check, so adding only the import would open a write path that anyone who reaches the port could use.
  - Mitigation: left as it is. Remove it, or repair it together with a caller check and tests. Moving it out is part of question 4 on issue #6048. If it is repaired instead, its log line must name the route (Orion asked for this).
- Severity: low.
  - Concern: the overflow check looks for phrases. A finished reply that quotes "prompt is too long" is treated as "could not answer".
  - Mitigation: the only effect is that one unanswered offer does not count as silence.
- Severity: low, older than this change.
  - Concern: a process that is killed outright leaves its offer open, and that counts as silence. A deploy does this only when a turn can not be cancelled within the stop time.
  - Mitigation: Risk 11 in PR #6040 has the plan.

- Severity: low.
  - Concern: a way that Orion mentions only in the words of a reply counts as not answered. Only `wiki way use` and `wiki way skip` count.
  - Mitigation: `wiki help` now says so. Whether silence in a review turn counts at all is question 3 on issue #6048, and waits on Juniper.
- Severity: low.
  - Concern: the always-on line is 85 characters longer in every turn that gets it.
  - Mitigation: without it, a turn learns of the command only from a question at the end of some pursuits.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6068
