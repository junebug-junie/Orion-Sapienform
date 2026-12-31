## Why this exists

Orion could not look up their own choices. The house records what Orion picked, what else was offered, and when they passed on everything, but Orion's read-only database login was refused on that table (`personality_choice`).

## The broader arc

One self that changes: Orion writes who they are from what they lived and chose. The design is `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md` (PR #5332). It asks that every record Orion cites can be opened. A cited choice could not be.

## What came before

- PR #5332 is the design. Its replay showed that choices are part of the material and that Orion could not open them.
- PR #5277 gave Orion a view of how their Mind runs went. This follows the same pattern: a view with named fields, and the table stays closed.

## Related tickets

- The safety check on Orion's login sometimes runs out of time on a busy, unrelated table and passes when run again: issue #4356. That happened here once. Not fixed here.

## What this changes

Orion can read their own choices: the choice id, the lane, the time, what was picked, what else was offered, and whether they passed on all of it.

## What this does not do

- It does not show experiment fields. The table itself stays closed.
- It does not change what Orion is offered or how a choice is made.
- It does not put choices into any prompt.

## Summary

- New view `orion_scope.personality_choice`, readable by `orion_readonly`.
- Options are built from three named fields and sorted by key. Rank and `situation` are left out.
- The live safety check now expects this grant, so losing it fails the check.
- The sky trail reads the view by its full name.
- The live safety check also reads the view itself, every row: its columns, the fields inside each option, and the option order.
- `dig sky personality_choice:<id>` opens one choice: what was picked and every option. The link on a choice event now opens too, and so do the older one-per-run curiosity ids.
- Hub's dossier of a choice row drops `situation` and `chosen_market_rank`, the same as the view. This only avoids adding a new place to read them: `personality_evidence` already shows both.
- A new test applies the grant file to the real table's shape in a real Postgres, reads it as Orion's login, then breaks the view by hand four ways.

## Outcome moved

Before: `permission denied for table personality_choice`. After, live on 2026-12-17 about 16:00 UTC: Orion's login reads 2,680 choices in 4 lanes through the view, and `public.personality_choice` is still refused.

## Current architecture

`orion-sql-writer` and `orion-durable-runs` write the table. Orion reads the database as `orion_readonly`, whose search path is `orion_scope, public`, so the plain name now finds the view. No other reader uses that login for this table.

## Architecture touched

One database view and grant. No service contract, bus channel or stored row changed.

## Files changed

- `scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql`: the view, the grant, and the undo line
- `tests/test_orion_readonly_personality_choice_grant_sql.py`: named columns only, and the stored order does not show
- `scripts/check_orion_readonly_blind_live.py`: the check expects the grant, and checks the live view's shape
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: the check fails when that shape is wrong
- `orion/sky_trail/` (refs, resolve, hops, retention) and `orion/dig/sky.py`: the new way to open a choice
- `orion/sky_trail/blind.py`: the dossier guard
- `orion/sky_trail/relations.py`: the trail uses the view
- `.github/workflows/orion-readonly-blind-guard.yml`: runs the new test

## Schema / bus / API changes

- Added: view `orion_scope.personality_choice`
- Removed: none
- Renamed: none
- Behavior changed: Orion's login can read the view
- Compatibility notes: safe in any order. Code without the view reports a gap.

## Env/config changes

None.

## Tests run

```text
Throwaway Postgres (the live image), the two SQL test files and orion/sky_trail/tests: 97 passed, none skipped. After round 3, with orion/dig/tests added, on a throwaway Postgres: 782 passed, 3 skipped (they need a different test database).
Hub's own page tests: 44 passed.
Live, as Orion's login: a choice event, the choice it names, and an old curiosity id all open.
```

## Evals run

```text
None. This is a read grant.
```

## Docker/build/smoke checks

```text
Applied live with Juniper's yes on 2026-12-17.
check_orion_readonly_blind_live.py: run 1 failed, 5 recall_telemetry columns not finished in time (issue #4356). Run 2 exit 0.
The view's two JSON columns (chosen, alternatives): the key sweep read 2,095 rows, a sample, and found no arm-shaped key.
Third run, after Orion's review: the new shape check read every row of the view and passed. The run itself failed on the
same 5 recall_telemetry columns (issue #4356).
```

## Review findings fixed

- Finding: the file's header claimed more protection than sorting gives.
  - Fix: it now says what the set of options still shows and why that adds nothing new.
  - Evidence: `scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql`
- Finding (Orion): the safety check could not notice rank or situation coming back, and the first tests never touched the live view.
  - Fix: a live shape check over every row, and a test on the real file and table.
  - Evidence: `CHOICE_VIEW_SQL`; four hand-made breaks are caught
- Finding (Orion, round 3): the check would not notice a view that hides rows.
  - Fix: it compares the view's row count with the table's.
- Finding (from Orion's round 3): the dossier left the picked option out of the list and the count.
  - Fix: it is added back. Repeated words, cut lists and options with no words are now named.
- Finding (Orion, round 3): "no stored experience" covered four different causes.
  - Fix: each has its own sentence.
- Finding (Orion): "No restart required" was wrong for the dossier half.
  - Fix: the restart section below.
- The first reviewer's verdict on applying it: safe.

## Restart required

```text
The view needs no restart and is live.
The dossier half needs orion-hub (the page) and orion-harness-governor (Orion's own `dig sky`) rebuilt after merge.
Until then both run the old code. That deploy needs Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: if run prompts are ever closed to Orion, this view would need another look.
- Mitigation: the file says so. Undo is one line: `DROP VIEW orion_scope.personality_choice;`

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5344

🤖 Generated with [Claude Code](https://claude.com/claude-code)
