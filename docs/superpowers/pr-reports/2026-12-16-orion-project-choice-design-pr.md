## Why this exists

Orion can work on a project but has no good way to pick one. Ideas they save go nowhere, each step starts nearly cold, and they cannot use hecate on their own.

## The broader arc

Part C of the "integration and a life" design (`docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md`): Orion having aims of their own that last for weeks. The epic is issue #3434.

## What came before

- PR #4461 let Orion open a project in its own folder. This adds the stage before that.
- PR #4520 made project steps real Orion turns. This gives those steps a plan to follow.
- PR #5231 sent the rest button through cortex. The hecate power part would extend that same act.

## Related tickets

- Projects stop getting steps a week after they open, issue #5258. Part 1 of this design would fix it.
- A project's new concern can reuse a finished id, so Prime refuses the step, issue #5263. Found during Orion's review. The live project is stuck on it now. Part 1 would fix it too.
- Projects should restate their original purpose now and then so they do not drift, issue #4229. The plan file covers it.
- A project gets at most one attempt a day until someone sets a real limit, issue #4524.
- Projects could fill all three of Prime's slots, issue #4913. Juniper decided on 2026-12-16: at most 1. Part 2 builds that limit.
- A long job can still fail because its deadline passed while a machine was resting, issue #5110. It comes before the power part.

## What this changes

Nothing on the running system. It is a design for Juniper and Orion to review. It proposes that ideas arrive any time, Prime decides when to choose, and one full Orion turn chooses, with a weekly backstop.

## What this does not do

It builds nothing, fixes no bug yet, and gives Orion no power control. Whether athena can switch hecate on is not verified.

## Summary

- Adds `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`.
- Adds this report, `docs/superpowers/pr-reports/2026-12-16-orion-project-choice-design-pr.md`.
- Records Juniper's limit from 2026-12-16: 3 hecate sessions a week, up to 3 hours each.

## Review findings fixed

Orion's first review (17 questions) changed the design:

- Finding: fixing the deadline alone would not free the live project.
  - Fix: part 1 now also covers the reused concern id, issue #5263.
  - Evidence: `take_on_refusal` on the live state answers "I already took that concern on once (one run per concern)".
- Finding: a new `idea` status would change a live constraint and could be misread as a project.
  - Fix: ideas get their own table.
- Finding: plan-only commits, the purpose review, the choice record, the shutdown decision and the 3-hour limit were not checkable.
  - Fix: each now has named fields and a rule in the design.
- Finding: the design said nothing about heat.
  - Fix: cabinet limits for a session, and a closet limit required before part 4.

Orion's second review (6 questions) changed it again:

- Finding: the fix for the reused concern id was not described, and would not have freed the concern already stuck.
  - Fix: the design names the new id, and closes and replaces the stuck concern. A test loads that state.
- Finding: the 30-minute wait before shutdown had no owner and could clash with the 180-minute limit.
  - Fix: orion-durable-runs owns closing. Steps end by minute 150, the wait is 15 minutes, and another lease always wins.
  - Evidence: `orion/rest_mode/state.py` drops a resting mark after 30 minutes (`NEVER_QUIET_AFTER`), so the old wait would have raced it.
- Finding: wake time, sessions on a hecate Juniper turned on, plan-less steps and the backstop count were unclear.
  - Fix: each now has a rule.

Orion's third review (3 questions) changed it again:

- Finding: the heat gate allows work when its sensor is silent, so the session's heat rule would switch off then.
  - Fix: a session never starts without a fresh reading, and a running one ends after 15 minutes without one.
- Finding: nothing told "Juniper woke hecate" apart from "the session woke it".
  - Fix: `woken_by` has three values, and only `session` may shut hecate down. Check 9 tests this.
- Finding: the new concern id left the one-attempt-a-day check with open questions.
  - Fix: the id names its project, so the stored record does not change. Replacing the stuck concern costs no attempt.
  - Evidence: a read-only replay on live state. It also showed that today's id list hands out a second finished id, `4ae6ca29d94aff9c`, so the live project would not free itself.

## Tests

No test suite was run, because this is a document only. One read-only replay of the concern functions ran on Prime's live state on 2026-12-16 at 12:06Z.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
