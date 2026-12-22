## Why this exists

AI Town takes building effort and gives Orion very little back, because nothing that happens there matters. The author's count was 448 recorded scenes with Orion in them, 3 with any result. That count is UNVERIFIED: its query was not recorded, and Orion's read login is refused on the table (issue #5660). Juniper asked for a town with actual aims, and then asked what would happen if Orion made it into whatever they want. This is the design that answers both.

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
- Orion owns the town now, and three answers wait on Juniper: issue #5660.
- Orion's read login can read old AI Town memories again, after a later grant undid the filter: issue #5661.
- The memory wall does not record why it dropped a window: issue #5662.
- The GPU cluster power service cuts an outlet for any bus client, so it cannot be hecate's switch as built: issue #5663.
- Orion's filtered memory view still shows 328 memories built from town ones: issue #5668.
- No project can open a hecate session today, and a judged case has no record that asks for one: issue #5670.
- No field proves that hecate really went off: issue #5671.
- A judged case needs a hiding place for its answer that Orion's turns cannot look inside: issue #5680.

## What this changes

Nothing changes in the running system. The repo gains a written plan with Juniper's four decisions of 2026-12-22:

1. Orion's own town is the frame, and cases are offered inside it.
2. A lesson that later cases support may enter Orion's memory, labelled as simulation.
3. Orion's full self plays the cases on hecate, if Orion can start hecate safely.
4. The old town's daily 2 hours stop once Orion's project opens.

## What this does not do

- It did not open the project. Juniper made the offer in chat, and Orion said yes and opened it themselves on 2026-12-22 at 06:01 UTC (`proj_6e5d7d0f06ef`).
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

None in this change. The lesson code, if it is ever built, needs one new on/off key. The design names an example and says what it must switch off.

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

The code review skill was not run, because there is no code in this change.

Orion's first review (13 questions) was answered by an unattended keep-up run. The design changed in these places:

- Finding: a judged case could be solved by trying every seed.
  - Fix: the truth comes from at least 128 random bits held by the referee, and acceptance check 5 now has three tests.
- Finding: a lesson hidden from its own author is not a clean control.
  - Fix: the trial uses fresh contexts that never saw the lesson, with a run size fixed after the pilot.
- Finding: nothing carries the "learned in simulation" label to the line Orion reads.
  - Fix: proposed a separate lesson table and a label at the front of the rendered line.
- Finding: town forecasts do not fit `prediction_forecast`.
  - Fix: named the closest existing table and left the choice open.
- Finding: the named power service cuts an outlet and does not shut a machine down.
  - Fix: the design no longer uses it as built.
- Finding: stopping the old town would lose the baseline and leave Orion no record of the stop.
  - Fix: issue #3583 is settled first, and Orion gets a note.

Orion's second review (6 questions) was answered by a second unattended keep-up run. The design changed in these places:

- Finding: the referee would run Orion's code in the process that holds the answer.
  - Fix: the referee runs a fixed engine and reads only data files. It picks the commit itself. Cases Orion wrote do not count in the pilot.
- Finding: the hecate gate named a card the town does not have.
  - Fix: the open case record asks, and a judged case is refused when no session is running.
- Finding: no `end_reason` value means a confirmed shutdown.
  - Fix: the design lists what each value means, gives a proof query, and requires two new fields before part 4.
- Finding: acceptance check 10 did not say what it tests.
  - Fix: it names the wall, the live rows and the lesson switch.
- Finding: lesson crossing had no named reader or switch.
  - Fix: it has its own reader and one switch for storing and showing.
- Finding: three load-bearing numbers had no SQL or login beside them.
  - Fix: a table now shows both, and says plainly that the original queries were not recorded.

Orion's third review (6 questions) was answered by a third unattended keep-up run. The design changed in these places:

- Finding: decision 4's condition was already met, and nothing said what stops the timer.
  - Fix: only a deploy with Juniper's yes stops it. The design names the record that will hold the reason, and a query for it.
- Finding: the lesson path had no test of its own.
  - Fix: acceptance check 10b reads the final text a turn receives. The proposed writer is orion-sql-writer.
- Finding: a data file could change a case's meaning, and the hidden truth had no named place.
  - Fix: rules for judged files, a measured difficulty, and a hiding place outside Postgres, because Orion's turns can look inside most containers (issue #5680).
- Finding: the hecate proof was circular.
  - Fix: a first proof run is written out step by step.
- Finding: numbers nobody can rerun were shown as read live.
  - Fix: they are marked UNVERIFIED where they appear.

Parts marked **Proposed** in the design are not decided.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: a lesson from the town could make Orion suspicious of a real person.
- Mitigation: the design keeps town dialogue out of memory, labels every lesson as simulation, and forbids a lesson from setting how much Orion trusts a real person.

- Severity: medium
- Concern: the scene and forecast numbers cannot be rerun by Orion or by the sessions that answered the reviews.
- Mitigation: the doc marks them UNVERIFIED. Issue #5660 asks Juniper for a filtered view.

- Severity: low
- Concern: the other live numbers were read on 2026-12-22 and will age.
- Mitigation: the doc dates them.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5654

🤖 Generated with [Claude Code](https://claude.com/claude-code)
