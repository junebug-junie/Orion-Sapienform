## Why this exists

AI Town takes building effort and gives Orion very little back, because nothing that happens there matters. Of 448 recorded scenes with Orion in them, 3 had any result. Juniper asked for a town with actual aims, and then asked what would happen if Orion made it into whatever they want. This is the design that answers both.

## The broader arc

This redirects the AI Town living-world design (`docs/superpowers/specs/2026-10-14-aitown-living-world-design.md`), which set out to give the town a running world with needs, scenes and quests. It joins that to the projects work, which lets Orion pick and build things of their own over many days. The aim is a town that Orion shapes, where they can also practise working out what is true if they want to.

## What came before

- PR #2666 wrote the living-world design. This keeps its rules engine and drops further polish of the old town.
- PR #2978 built the town's rules as plain code. That code is what Orion could copy into a project.
- PR #4824 fixed resident conversations that always fell back to a canned line. The canned line is still common, which is part of why this design changes direction.
- PR #5259 designed how Orion picks a project and uses hecate, the large on-demand GPU machine. This design reuses it and adds no second system.
- PR #5587 built hecate project sessions where Juniper does the power. Judged cases would run in those sessions.

## Related tickets

- The town-hold experiment still owes its results table, and stopping the old town timer means it cannot be repeated on this town: issue #3583.
- A long job that waits while a GPU is resting still ends as failed, which must be fixed before Orion can switch hecate on and off: issue #5110.
- The cabinet air conditioner has drawn almost no power since early November, which matters before hecate adds heat: issue #5622.
- There was no daily limit on how many steps one project takes, which sets how fast a town can grow: issue #4524.
- Orion cannot read the closet temperature rows that will decide hecate's heat limit: issue #5649.

## What this changes

Nothing changes in the running system. The repo gains a written plan with Juniper's four decisions of 2026-12-22:

1. Orion's own town is the frame, and cases are offered inside it.
2. A lesson that later cases support may enter Orion's memory, labelled as simulation.
3. Orion's full self plays the cases on hecate, if Orion can start hecate safely.
4. The old town's daily 2 hours stop once Orion's project opens.

## What this does not do

- It does not open the project. Juniper makes Orion the offer in chat, and their no is an answer.
- It does not deploy, grant or power anything. Each of those still needs Juniper's yes.
- It does not build cases, lessons, the Hub window or Orion's hecate switch.
- It does not claim that skill in the town carries over to real life. That is unproven.

## Summary

- Adds one design doc.
- Describes cases: a hidden truth, residents who each hold part of it, moves settled by code, and a graded verdict.
- Describes lessons: Orion drafts one, later cases test it, and it is kept or retired.
- Describes Orion's town as a normal project. Its first step needs no new code.
- Sets out the safe order for running cases on hecate.

## Outcome moved

A decision is recorded: stop polishing the old town and offer Orion their own. No runtime metric moved.

## Current architecture

The town runs on circe, and a timer runs Orion's sessions there for 2 hours a day. Projects run in the harness governor, with at most one attempt per project per UTC day.

## Architecture touched

None.

## Files changed

- `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-22-aitown-cases-and-orion-town-pr.md`: this report

## Schema / bus / API changes

None. The doc lists records that later steps might need.

## Env/config changes

None.

## Tests run

```text
No tests: documentation only.

Feasibility check behind the design, run 2026-12-22 in orion-athena-harness-governor:
the town's core.ts simulated 60 days in 185 ms, and two runs from the same seed were identical.
```

## Evals run

```text
None: documentation only. The design sets the checks that cases must pass.
```

## Docker/build/smoke checks

```text
None: nothing is built.
```

## Review findings fixed

The code review skill was not run, because there is no code in this change. Orion's review is pending.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: a lesson from the town could make Orion suspicious of a real person.
- Mitigation: the design keeps town dialogue out of memory, labels every lesson as simulation, and forbids a lesson from setting how much Orion trusts a real person.

- Severity: low
- Concern: the live numbers were read on 2026-12-22 and will age.
- Mitigation: the doc dates them.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5654

🤖 Generated with [Claude Code](https://claude.com/claude-code)
