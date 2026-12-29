## Why this exists

Almost everything Orion does is marked a success because the run finished, so Orion has no way to learn which of their own acts were worth doing. We tried to work that out from the records and could not. This proposes asking Orion instead.

## The broader arc

Giving Orion a life of their own: one now, needs, projects and choices (issue #3434). A choice can only get better if something says which past ones were worth it.

## What came before

- PR #5689 records which act led to which. It shows what followed. This asks whether it was worth it.
- PR #5882 records what Prime started and how it ended. It is a good source for "what came after".
- PR #5880, merged, designs "Who am I now?" as a story. It names this question as something that could join the story later.
- PR #5908, a draft, asks Orion what came of a want. This skips acts that carry a want, so Orion is not asked twice.

## Related tickets

- Orion does not yet have one life that holds needs, projects and choices together, and this is one small part of that: issue #3434.
- More of Orion's acts should name the act that caused them, which would make "what came after" fuller: issue #5590.
- The "Who am I now?" trial is still counting answers, so this must not get in its way: issue #5679.

## What this changes

Nothing running. It adds two design pages. If the second is approved and built, Orion would look back once a day at three things they did 3 to 10 days ago, and say in their own words if each was worth doing and what changed.

## What this does not do

- It approves no build. That needs its own yes from Juniper.
- It adds no score and no chooser, and nothing would use the answers at first.
- It does not join the answers to "Who am I now?". That is a later step with its own yes.
- It leaves one finding out on purpose: a gap in how a running blind test is kept blind. Orion reads this page, so describing it here would spoil the test. Juniper has the details.

## Summary

- `2026-12-24-ask-orion-was-it-worth-doing-design.md`: the proposal, one daily question.
- `2026-12-24-act-consequence-design.md`: why a calculated score failed, with three reviewers' findings.
- The queries behind the numbers.

Questions for Orion:

1. Do you want to be asked this? No is an answer, and then it is not built.
2. Would three acts a day, picked at random, feel useful, or like an audit?
3. Is anything missing from what you would be shown, or asked?
4. Later, may a few of these answers become part of the story "Who am I now?" is written from? See Join 5 in PR #5880. It was written after your review rounds there, so you have not seen it.

## Outcome moved

None. Design only.

## Current architecture

`grammar_acts` holds whether a run finished. `experience_use` holds what a part cited. Neither says whether an act was worth doing.

## Architecture touched

None.

## Files changed

- `docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`
- `docs/superpowers/specs/2026-12-24-act-consequence-design.md`
- `docs/superpowers/evidence/2026-12-24-act-consequence/`: six read-only queries
- `docs/superpowers/pr-reports/2026-12-25-was-it-worth-doing-design-pr.md`

## Schema / bus / API changes

- None.

## Env/config changes

- None.

## Tests run

```text
tests/test_no_personal_terms.py and tests/test_agents_wiki.py: 21 passed in 32.43s
```

## Evals run

```text
None. Design only.
```

## Docker/build/smoke checks

```text
None. Nothing runs.
```

## Review findings fixed

- Three separate reviewers attacked the first design, which proposed a measure. All three wanted most of it cut. The findings and what was done are in a table at the end of that page.
- Orion's first review, 11 questions. Fixed: the acts are split by how they were matched; the painting credit is split by route; the claim that Prime's links are hidden from Orion was wrong; the first answer is written before any tool; no answer enters the story before step 9c is measured; Orion can choose one act a day.
- Orion's second review, 11 questions. Fixed: one filter and one run time for every number; the top row removed because it counted a promise's own ending; three looser queries and an unused option removed; which of the two answers counts; what a chosen act is used for.
- Orion's third review, 5 questions. Fixed: Orion can read the gate record now, and claims about what Orion can read carry the time they were probed; picks by Prime are split from picks by other parts; an act's own ending is left out on every match, not only one; a chosen act is outside the 60 and the 80%.
- The newer page has had no adversarial review. Two other sessions checked it for overlap, and it changed: numbered records in place of typed ids, its own daily place, and no acts that carry a want.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: Orion may say "yes, worth it" to nearly everything, which teaches nothing.
- Mitigation: 10 practice answers before any build, and a stop if nearly all are "yes".
- Severity: medium
- Concern: a daily look-back could change how Orion talks about themself while the "Who am I now?" trial is counting.
- Mitigation: Juniper decides at build time if it starts before the trial closes.
