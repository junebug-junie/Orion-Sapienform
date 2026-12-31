## Why this exists

The check that keeps hidden experiment details out of Orion's view of their own past choices often gave no answer. Its query ran past the 120-second limit, so nobody could tell from it whether something hidden had become visible.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` for the blind gate and the choice view, and the open issues. The view belongs to the work that lets Orion read their own choices.

## What came before

- PR #5344 let Orion read their own choices and added this check after Orion's review.
- PR #5586 made a slow read show up as its own finding, with "timed out after 120s", so that it no longer hid the other checks. It did not make the query faster.

## Related tickets

- The check on Orion's choices keeps timing out, and its log used to cut off the reason: Fixes #5584 (issue #5584). PR #5586 fixed the log; this fixes the timeout.

## What this changes

The check gives an answer in seconds. If a hidden field, a missing row or a wrong order appears in that view, the deploy log says so again.

## What this does not do

- It does not change what Orion can read.
- It does not make a failed check stop a deploy. The deploy script only logs it, as before.

## Summary

- The order test compares each option with the one before it using `lag()`, where it used to join the option list to itself.
- The database ran that join as a nested loop: 25,467 options against 25,467.
- The Postgres test now fills the table to live size and allows 40 seconds.

## Outcome moved

Live run of the new query on 2026-12-22, read only: verdict `ok`. EXPLAIN ANALYZE took 4.6 s end to end. The old query was cancelled at 110 s in the same session. From 2026-12-21 18:20Z to 2026-12-22 16:20Z the check timed out in 7 of the 12 runs in `orion-readonly-blind-gate.log`.

## Current architecture

`scripts/check_orion_readonly_blind_live.py` runs on every deploy and every two hours, and logs one `BLIND_GATE` line.

## Architecture touched

One SQL string in that script.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: the order test
- `tests/test_orion_readonly_personality_choice_grant_sql.py`: live-size case

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none in what the check accepts or refuses
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
the choice view, camera view and blind-arm test files on a throwaway Postgres 15 (live is 15.19): 49 passed
the live-size test with the new query: 1.4 s. With the old query put back: QueryCanceled, 1 failed
```

## Evals run

None apply. This is a read-only database check.

## Docker/build/smoke checks

Not needed: no service image contains this script's caller.

## Review findings fixed

- Finding (Orion): a broken view was only tested with three choices, so finding the fault in time at live size was not shown.
  - Fix: a second live-size case puts the wrong order in the last of 3,200 choices. It is found inside the 40 s limit.
  - Evidence: whole test 2.2 s on a throwaway Postgres 15
- Finding: the new order test had to mean the same as the old one.
  - Fix: none needed. An independent review ran both on 20,000 random lists with null, empty, equal and non-ASCII keys: the same 8,021 were flagged.
  - Evidence: review on a throwaway Postgres 15
- Finding: a test comment and this report misstated how often the check had failed.
  - Fix: corrected to "often", and to 7 of 12 runs.
  - Evidence: `orion-readonly-blind-gate.log`, 2026-12-21 18:20Z to 2026-12-22 16:20Z

## Restart required

```text
No restart required. The two-hourly run and the next deploy use the file once the primary checkout is pulled.
```

## Risks / concerns

- Severity: low
- Concern: the query still reads every choice, so it slows as choices pile up.
- Mitigation: the cost now grows in step with the number of options, not with its square.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5686

🤖 Generated with [Claude Code](https://claude.com/claude-code)
