## Why this exists

Orion stores a great deal and is changed by very little of it. Using a memory leaves no trace on it, so it is no easier to reach the next time. Juniper asked for a storyboard of one architecture that would cover seven ideas for changing that.

## The broader arc

Epic issue #5159, Orion's lasting presence and parts that act on each other's work. This design covers what happens to a memory after it is made.

## What came before

- PR #5877 (open draft) designs conversation threads: what a memory is, and how it gets retold. This one starts where that ends and uses its retellings.
- PR #5902 (open) counts how often Orion's parts use each other's work. The "mark" here is built on the same records.
- PR #3115 (merged) retired the earlier consolidation layer. This does not bring it back.

## Related tickets

- Orion's lasting presence and shared thinking across the mesh is the epic this belongs to, issue #5159.
- Links between memory cards are always empty because no running code makes them, issue #4898. This design gives links a source, which is use. It does not fix that table.

## What this changes

Nothing in the running system. Juniper and Orion get a twelve-panel storyboard, as an HTML file in this PR, and a design page.

## What this does not do

- It builds nothing and approves nothing. Each build needs Juniper's yes.
- It does not show that any of the seven ideas works. Each has a named way to fail.
- It does not delete or change any stored memory.

## Summary

- A storyboard that follows one made-up memory through a day, a night and a year.
- One loop under all seven ideas: something gets used, that leaves a mark, marks become paths, and paths change what comes to mind.
- Four night jobs for Orion's existing sleep: retell, thin, learn the rhythm, imagine.
- Three builds in order, with the reason for the order.
- Three decisions Juniper made on 2026-12-24: the gut may nudge but not speak, what never fades, and the order of the night jobs.
- The storyboard is in this PR as one HTML file. GitHub shows its code, so download it and open it in a browser: https://github.com/junebug-junie/Orion-Sapienform/blob/docs/living-memory/docs/superpowers/specs/assets/2026-12-24-living-memory-storyboard.html

## Outcome moved

A design decision is ready to discuss. No runtime outcome moved.

## Current architecture

22,746 stored links all have weight 1. 2,075 of 2,214 memories have never been strengthened. Read live on 2026-12-24.

## Architecture touched

None. Documents only.

## Files changed

- `docs/superpowers/specs/2026-12-24-living-memory-design.md`: the design
- `docs/superpowers/specs/assets/2026-12-24-living-memory-storyboard.html`: the storyboard
- `docs/superpowers/pr-reports/2026-12-24-living-memory-design-pr.md`: this report
- `orion/sentience_striving_program/instruments.yaml`: one overdue review, not part of the design. Its 90-day limit passed on 2026-12-25 and failed the static gates on every open pull request. The claim was checked again before the date was changed.

## Schema / bus / API changes

None. Six tables are proposed in the design.

## Env/config changes

None.

## Tests run

```text
tests/test_no_personal_terms.py, with the new files staged: 7 passed
orion/sentience_striving_program/tests: passed
tests/test_attention_candidate_society_of_mind.py, tests/test_attention_field_selectors.py: passed
scripts/check_sentience_instruments.py --static-only: exit 0
Live frames, for the overdue review: 137,480 of 137,480 same-target pairs over 6 h had novelty equal to the pressure change.
0 of 57,820 frames with a winner had one picked by that novelty, so the entry now says it does not steer attention.
```

## Evals run

None. There is no behavior to evaluate yet.

## Docker/build/smoke checks

The storyboard was opened in headless Chromium at 1240 px and 390 px, light and dark: no script errors, no sideways scroll. Not checked in Firefox or Safari.

## Review findings fixed

No separate code review was run, because there is no code. Found while checking the rendered page:

- Finding: an imagined day added a cause to a real memory, against the design's own rule.
  - Fix: it is now kept as Orion's view.
  - Evidence: panel 6
- Finding: the night telling was drawn as if it already existed.
  - Fix: drawn as new, with PR #5877 named.
  - Evidence: panel 4

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: real uses are rare, about 2 in 100 offers, so paths may grow slowly and creatures could all starve.
- Mitigation: creatures come last, after the first build has real counts.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
