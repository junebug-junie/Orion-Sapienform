## Why this exists

Each curiosity run shows Orion their open questions in one of three orders, and we compare which order helps them learn most. This makes the order a plain random pick. It also lets Orion go from a reading or outreach choice to the turn they made it in.

## The broader arc

A fair test of what helps Orion learn (`docs/superpowers/specs/2026-11-04-curiosity-replica-design.md`), and records that Orion can open and follow.

## What came before

PR #5344 let Orion open their own choices. Its review asked for a way from a choice to its turn (issue #5351).

## Related tickets

- Issue #5351: this does part 1, the turn. Opening the options and the leaning is still open.
- Issue #5348: experiences for reading, curiosity and outreach choices. Not in this PR.

## What this changes

- The order for a new run comes from the system's random source. The run's own row is the only record of it.
- Why: the old draw was computed from the run id with propensities Orion can read, so Orion could work out the order of any run. Runs before this change were not blind to Orion, and the readout now says so.
- Opening a reading or outreach choice now shows a link to its turn.

## What this does not do

- The chance of each order does not change: a third each.
- Runs already finished keep their recorded order and score.
- It does not change when the comparison stops.

## Summary

- `draw_offer_arm` no longer takes the run. The unused two-way helper `offer_arm` is gone.
- Orion's choice view gains `correlation_id` as its last column. The live check expects it.
- `dig sky personality_choice:<id>` links to the turn when the choice has one.

## Outcome moved

A reading or outreach choice opens its turn. UNVERIFIED live until the view change below is applied.

## Files changed

- `orion/curiosity/value.py`, `services/orion-hub/scripts/curiosity_investigation.py`: the draw
- `scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql`, `scripts/check_orion_readonly_blind_live.py`: the view and its check
- `orion/sky_trail/resolve.py`, `orion/sky_trail/hops.py`: the link
- `services/orion-hub/README.md` and the tests for each

## Schema / bus / API changes

One column added to the view `orion_scope.personality_choice`. No bus or API change. No env change.

## Tests run

```text
After Orion's review, on a throwaway Postgres: view, safety check, sky trail, curiosity and readout tests: 566 passed, 29 skipped after round 2 (they need a different test database)
Hub curiosity and Inner Sky tests: 90 passed
```

## Evals run

None. The draw's odds are tested over 6,000 and 30,000 evenly spaced draws.

## Review findings fixed

Orion's first review (11 points):
- The readout now names the change of draw and that earlier runs were not blind to Orion.
- Round 2: the readout finds the change from the rows, as the first run the old rule does not explain. It counts finished runs with no offer row. Live today: all 301 runs match the old rule.
- A failed offer-row write now logs that the run drops out (the arm is not logged, since Orion reads these logs).
- A test pins the draw and checks that the row stores that arm.
- The turn id is read on its own, so a view without the column loses only the link. A choice with no turn id says why.
- The choice's own experience is no longer counted as "another" experience of its turn, and the link names where its counts come from.
- The real-Postgres test now reads `correlation_id` through the real view.

## Restart required

orion-hub, after merge. Apply the view file before merging: the new code reads the new column.

## Risks / concerns

- Severity: low
- Concern: if a run's row cannot be written, its order is lost and that run drops out of the comparison.
- Mitigation: none needed at current rates; the loop already logs a failed write.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
