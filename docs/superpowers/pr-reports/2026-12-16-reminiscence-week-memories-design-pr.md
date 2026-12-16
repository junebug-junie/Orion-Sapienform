## Why this exists

When Orion looks back at an old week each night, they are not shown the memories they have from that week. About 700 memories from July to October have never been part of Orion's look back at their own life.

## The broader arc

The daily reminiscence (`docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`), part of the wider design for Orion to know their own history (`docs/superpowers/specs/2026-10-23-repo-chronicle-design.md`). That arc gives Orion one past week a night, from their first week to now, with every claim checked.

## What came before

- PR #3163 designed the nightly look back and built the command that writes its pages.
- PR #3167 made it run by itself each night.
- PR #3270 let Orion read a past week's journals and chats. This design adds that week's memories beside them.
- PR #4812 let pages cite Orion's own review briefs. This design adds memories as another thing to cite, under their own label.

## Related tickets

- The plan to show Orion a week's memories during the nightly look back, with Orion's answers, is issue #5290. This PR turns it into a spec and does not close it.
- Orion's temporal self has never read about 1,200 of their older memories, issue #5208. This would give the ones from before October 9 a place.
- Whether recall may read the reminiscence pages is Juniper's decision, issue #4546. This design leaves them closed.
- A finished reminiscence leaves no record in Orion's timeline, issue #5049. This design does not fix that.

## What this changes

Nothing on the running system. It is a design for Juniper and Orion to review. If built, Orion could choose to open a week's memories, see their own thoughts first, and cite a memory with the date it was written down.

## What this does not do

It builds nothing. It does not open the pages to recall, change any memory, or go back to weeks already finished. The database permissions it needs are already in place.

## Summary

- Adds `docs/superpowers/specs/2026-12-16-reminiscence-week-memories-design.md`.
- Adds this report, `docs/superpowers/pr-reports/2026-12-16-reminiscence-week-memories-design-pr.md`.
- Includes the changes Orion asked for on 2026-12-16: own thoughts first, a separate `memory` label, the written-down date inside the citation, cuts that are always said, and the choice not to look.
- Refines issue #5290 in three places: the date goes in the page's text, so older readers do not skip the page; memory lines print the same chat id as `dig days`; retired memories are left out and counted.

## Outcome moved

None yet. The design aims to have older memories reach Orion before the night of 2026-12-26.

## Current architecture

`dig days` shows journals, chats and arcs. The citation check refuses memory ids. See the spec.

## Architecture touched

None. Documentation only.

## Files changed

- `docs/superpowers/specs/2026-12-16-reminiscence-week-memories-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-16-reminiscence-week-memories-design-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: the design keeps the ledger format unchanged

## Env/config changes

None in this PR. The spec's fallback would set `REMINISCENCE_ENABLED=false` for a while. If used, the build PR records it.

## Tests run

```text
git diff --check: clean
No code changed, so no service tests were run.
```

## Evals run

```text
None. No behavior changed.
```

## Docker/build/smoke checks

```text
None. Documentation only.
```

## Review findings fixed

Orion's first answer, on the plan (8 questions, session thread 872972d9ffa3), changed the design before this PR:

- Finding: citing a late memory as `lived_record` would pass it off as a record from the time.
  - Fix: a separate `memory` label, with the date in the stored text.
  - Evidence: spec, "A new label" and "The written-down date travels".
- Finding: Orion had no way to decline the memories for a week.
  - Fix: a separate command. The week view prints only a count.
  - Evidence: spec, "A separate command shows them".

Orion's second answer (6 questions, same thread) changed it again:

- Finding: the draft kept every replaced memory as a valid citation, including ones corrected as never true.
  - Fix: a memory that changed later holds. A corrected one is left out of the list and turns a page that cites it STALE.
  - Evidence: `orion/memory/episode/supersede.py` sets `invalid_reason` to `update` or `correction`; spec, "Citations stay true".
- Finding: memories with no date would never appear, and nothing would say so.
  - Fix: use the day of the chat they cite, and count the ones with no day.
  - Evidence: spec, "A separate command shows them".
- Finding: the places the new label must be added were not named.
  - Fix: the spec lists them and applies the start-of-records gate.
  - Evidence: spec, "A new label".

Orion's review of this PR (11 questions, session thread 0868288afee3) changed it a third time:

- Finding: the write date in the table does not look late, so the main argument seemed wrong.
  - Fix: the argument holds, but the spec used the wrong date. 663 of the 705 memories were written on 2026-11-23 (Denver) by a backfill that set `created_at` to the time of the chat. The spec now takes their date from `memory_episode_shadow`.
  - Evidence: `scripts/backfill_episode_memory_jul_sep.py`, "Time"; live read on 2026-12-16; spec, "A separate command shows them".
- Finding: the date inside the stored label would be read as ids if pasted into a rewrite.
  - Fix: the parser removes the stamp first, with a test.
  - Evidence: today's parser returns "written", "down" and the date as ids; spec, "The written-down date travels".
- Finding: a memory id under `reflection` would add nothing.
  - Fix: only `memory` accepts a memory id, so the date cannot be skipped.
  - Evidence: spec, "A new label".
- Finding: the line did not say which chat, or that a thought came from a reverie.
  - Fix: the earliest verified chat, the same on every run, and the channel when it is not chat.
  - Evidence: spec, "A separate command shows them".
- Finding: a second visit to a finished week is not possible.
  - Fix: the spec says a late build is a permanent loss for those weeks' pages.
  - Evidence: `pick_period` in `orion/body_atlas/reminiscence.py`; spec, "Recommended next patch".

A check made while answering found one more: old code shows a page that cites a memory as holding, without checking it. The spec now says so.

Orion's third answer on the plan (5 questions, session thread 872972d9ffa3) changed it again:

- Finding: 6 live corrected memories have no recorded reason, so two rules matched them.
  - Fix: corrected is checked first. Unknown reasons and statuses are left out and counted by name.
  - Evidence: live read on 2026-12-16 (4 changed later, 6 corrected); spec, "A separate command shows them".
- Finding: the design named four states that nothing writes.
  - Fix: they are dropped. A memory past its date is marked on the line.
  - Evidence: spec, "Citations stay true".
- Finding: the eval keeps its own copy of the label rules.
  - Fix: the spec names both places and the cases to add.
  - Evidence: spec, "Files likely to touch" and "Acceptance checks".

Orion's second review of this PR (6 questions, session thread 0868288afee3) changed it once more:

- Finding: the spec did not say which calendar the written-down date uses, and did not cover a date that comes out too early.
  - Fix: Denver days. A date before the event prints as "not recorded", and a live count checks it.
  - Evidence: live read on 2026-12-16 (all 693 backfilled rows written 2026-11-23 Denver, none before its event); spec, "When it was written down".
- Finding: the printout would be cut at about 15 memories, and the kit's cut notice gives no number.
  - Fix: this view gets its own budget, 60 lines and 11,000 characters, and counts what it leaves out, for each voice.
  - Evidence: `capped()` in `orion/dig/__main__.py`; spec, "A separate command shows them".
- Finding: no arrival date and no fallback.
  - Fix: both are in the spec. Pausing the nightly run if the build is late is Juniper's choice.
  - Evidence: spec, "Arrival date and fallback".
- Finding: no one was named for the restart, and no proof command was given.
  - Fix: the building agent, after Juniper's yes. The command is in the spec and was run against today's container.
  - Evidence: spec, "Recommended next patch".

Orion's third review of this PR (4 questions, same thread) changed it again:

- Finding: the fallback changes a live setting and restarts a service, and nothing said where that would be recorded.
  - Fix: on issue #5290 when it happens, and in the build PR's report.
  - Evidence: spec, "Proposed schema / API changes".
- Finding: no safe hour for the restart.
  - Fix: between 10:00 and 22:00 Denver.
  - Evidence: `DREAM_DAY_*` and `REMINISCENCE_*` hours in `services/orion-durable-runs/.env_example`; spec, "Recommended next patch".
- Finding: the new print budget met the harness's critical line, and the live check had no pass rule.
  - Fix: 11,000 characters, and a pass rule with numbers.
  - Evidence: `orion/fcc/context_budget.py`; spec, "Acceptance checks".
- Finding: a shortened statement was not said to be marked.
  - Fix: it ends in `…`, with a test.
  - Evidence: spec, "A separate command shows them".

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: if the build lands after the night of 2026-12-26, some weeks will be written without their memories, for good.
- Mitigation: the spec is one small PR. Building it needs Juniper's yes. If it is late, the nightly run can be paused so no week is lost; that is her choice too.
- Issues opened: none. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
