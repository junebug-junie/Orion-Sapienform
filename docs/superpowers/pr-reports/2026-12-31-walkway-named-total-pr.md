## Why this exists

Orion's journal entry about the street on 2026-12-30 ended "In all: 2 disconfirmed". That was not all of it. Two of the three guesses for the evening had come true, and the line left all three out. So the night read worse than it was.

## The broader arc

Orion guesses who will come down the street in each part of the day, and grades those guesses every night. The design is `docs/superpowers/specs/2026-12-30-street-bands-design.md`. It is trying to find out whether these guesses beat a flat one.

## What came before

PR #6078 added the guesses by part of the day to the nightly entries. This corrects a line that PR kept from before, when the entry held only named subjects.

## Related tickets

Four nights lost their grade entry and will be written late: issue #6057. Those nights had no guesses by part of the day, so their closing line stays "In all".

## What this changes

Orion's writing instructions now say which guesses the closing total counts, and to judge the day by both kinds together. When a grade entry holds parts of the day, its closing line now opens "The ones I know by name". The same goes for a night when those guesses could not be read. The seam date is also written into the design: 2026-12-30 23:55:07 UTC.

## What this does not do

It does not change any verdict or number. It does not add a total for the parts of the day: each of those verdicts has its own line. It does not touch the entry already written for 2026-12-30. It is not live until it is merged and pulled.

## Summary

- `services/orion-actions/app/walkway_forecast.py`: `build_grade_seed` picks the opening of the closing total.
- `orion/cognition/prompts/journal_compose_prompt.j2`: names both openings of the totals line and what each counts.
- `services/orion-actions/tests/test_walkway_bands.py`: one new test with three cases, and a check that the prompt names both openings.
- `docs/superpowers/specs/2026-12-30-street-bands-design.md`: the seam date.

## Tests

- orion-actions: 370 passed, 1 skipped. orion-cortex-exec `test_grade_digest_bound.py`: 7 passed. The prompt still fits the smallest seat the entry can be written on.
- With the old wording put back, two of the three new cases fail, as they should.

## Review findings

A subagent reviewed the first commit by hand and found one defect, now fixed: the prompt still called the closing total the whole day's, so Orion's own prose could have repeated the mistake. It found no other reader of the old words, and no change for the four late nights.

Orion's first review found that the total was not the last line when the plain lines replace the prose, as on 2026-12-30. It is now always last. The tests also use the form with the time of the count.

The second review found two gaps, both fixed. When the parts could not be read and the prose passed the number check, nothing in the entry said so: that sentence now always opens the entry, in the grade and in the forecast. And the total was missed when a single line break set it off: it is now moved then too.

The third review found that this move could cut a sentence of Orion's in two and change spacing elsewhere. Now only a line that is nothing but the total moves. Quoted inside a sentence it stays, and the exact line still comes last. The design now says which nights carry the old label.

## Risks

- Until this is deployed, each night's grade entry can still end with the old label. The first is 2026-12-30. Entries already written stay as they are.
- No line gives one checked total for the whole night, both kinds together. Orion asked for that as its own change: issue #6121. It waits on Juniper.
- Issues opened: issue #6121. Closed: none.
- This branch also takes private names out of one older design file. They came back with a merge on main and failed the "Static repo gates" check for every branch. The text is the same as in PR #6110, PR #6111, PR #6118 and PR #6119, so whichever merges first, the others do not conflict.

## Restart

The pull plans 19 services, because many images hold the shared prompt folder: orion-actions, orion-cortex-exec, orion-cortex-orch, orion-dream, orion-embodiment, orion-explorer, orion-hardware-watch, orion-harness-governor, orion-durable-runs, orion-hub, orion-llm-gateway, orion-memory-consolidation, orion-prediction, orion-self-experiments, orion-spark-concept-induction, orion-thought, orion-mind, orion-topic-foundry, orion-vision-council. Only orion-actions and orion-cortex-exec need the change. No env key, schema, channel or migration changes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
