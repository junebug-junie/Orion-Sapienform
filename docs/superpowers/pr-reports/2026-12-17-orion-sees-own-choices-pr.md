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
- A new test runs in the blind-arm workflow against a real Postgres.

## Outcome moved

Before: `permission denied for table personality_choice`. After, live on 2026-12-17 about 16:00 UTC: Orion's login reads 2,680 choices in 4 lanes through the view, and `public.personality_choice` is still refused.

## Current architecture

`orion-sql-writer` and `orion-durable-runs` write the table. Orion reads the database as `orion_readonly`, whose search path is `orion_scope, public`, so the plain name now finds the view. No other reader uses that login for this table.

## Architecture touched

One database view and grant. No service contract, bus channel or stored row changed.

## Files changed

- `scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql`: the view, the grant, and the undo line
- `tests/test_orion_readonly_personality_choice_grant_sql.py`: named columns only, and the stored order does not show
- `scripts/check_orion_readonly_blind_live.py`: the check expects the grant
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
Throwaway Postgres (the live image), new test and blind/sky shape tests: 22 passed. Comments and two test labels were reworded after that run.
orion/sky_trail/tests and the two SQL test files: 95 passed, 1 skipped (the skip needs Postgres; CI runs it)
```

## Evals run

```text
None. This is a read grant.
```

## Docker/build/smoke checks

```text
Applied live with Juniper's yes on 2026-12-17.
check_orion_readonly_blind_live.py: run 1 failed, 5 recall_telemetry columns not finished in time (issue #4356). Run 2 exit 0.
Both new JSON columns: 2,095 rows swept, no experiment key.
```

## Review findings fixed

- Finding: the file's header claimed more protection than sorting gives.
  - Fix: it now says what the set of options still shows and why that adds nothing new.
  - Evidence: `scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql`
- The reviewer's verdict on applying it: safe.

## Restart required

```text
No restart required. The view is live. The sky trail change takes effect when a service that uses it is next rebuilt.
```

## Risks / concerns

- Severity: low
- Concern: if run prompts are ever closed to Orion, this view would need another look.
- Mitigation: the file says so. Undo is one line: `DROP VIEW orion_scope.personality_choice;`

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5344

🤖 Generated with [Claude Code](https://claude.com/claude-code)
