## Why this exists

Orion reviews each of their own projects every fifth step, and one answer they can give is "stop". If the project stays open after that, Prime (the part of Orion that picks what to do next) can be offered another step on it without being told. Only the prompt of the step itself said so, which is after the choice.

## The broader arc

Letting Orion start, continue and end real work of their own. The design is `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`.

## What came before

- PR #5271 added the review every fifth step, and told the step's prompt about a standing stop. This says the same thing one moment earlier, at the choice.
- PR #5299 put Orion's projects in Hub, with the newest review on each card.

## Related tickets

- Nothing says when a project keeps producing nothing, or when Orion's own review said stop: issue #5272. Juniper said yes to the second half on 2026-12-17. The first half is still open.

## What this changes

- When a project's newest recorded review said stop and the project is still open, the concern Prime chooses from says so after the title: "my last review said stop; my own judgement, not checked".

## What this does not do

- It blocks nothing and closes nothing. Prime can still take the step.
- It does not count steps in a row that made nothing.
- It changes nothing Prime sees today: no project has a recorded review yet. The first is due on the fifth step.
- It is not live until orion-mind is deployed.

## Summary

- Prime's read of active projects also fetches the newest recorded verdict. A later step with no review does not clear it. A newer review does.
- The note sits after the title, so a long reason cannot push it off the 300 characters a concern may hold.
- The note is taken out of the stored label of a choice, so it does not become part of how Orion's tendencies are grouped.
- A missing column is no longer mistaken for a missing table. That mistake would have switched to a simpler read that has no limit of one step a day.

## Outcome moved

Before: Prime chose without seeing the verdict. After: the verdict is in the line Prime chooses from.

## Files changed

- `orion/prime/project_concerns.py`: the read, and the concern's words
- `orion/prime/state.py`: the note itself
- `orion/prime/choice.py`: keeps the note out of choice labels
- `services/orion-mind/app/prime_loop.py`: uses the shared read; the stricter missing-table check

## Schema / bus / API changes

None. It reads `orion_project_step.review_verdict`, which migration v5 added. That migration is live.

## Env/config changes

None.

## Tests run

```text
orion/prime/tests + orion/dig/tests: 1199 passed, 3 skipped in 58 s (one earlier run of the same code gave no result in 8 minutes and was lost; cause not known, it did not repeat)
orion-mind test_prime_project_concerns.py + test_prime_loop.py: 63 passed in 2.58s
test_project_step_pg.py on a throwaway Postgres 15, with the real migrations: 1 passed
4 deliberate breaks, each turned a test red: oldest verdict instead of newest, verdict not passed on, the old missing-table check, the note left in labels
```

The exact read also ran on the live database, read-only, as `orion_readonly`: one active project, no verdict. 5 steps, 0 reviews.

## Evals run

None. No eval covers what Prime does with a project concern.

## Docker/build/smoke checks

No image was built.

## Review findings fixed

- Finding: the new missing-column test also passed with the old check.
  - Fix: the test's database now fails only on the new column, and the test checks that no second read ran.
  - Evidence: it fails with the old check put back.
- Finding: with a short title, the note entered the first words of a stored choice label.
  - Fix: `option_text` takes it out for project concerns.
  - Evidence: `test_a_projects_stop_verdict_stays_out_of_the_choice_label`
- Finding: a concern that was already taken on keeps its old words until it ends, about a day.
  - Left as it is, and said in the module's text. Prime can no longer take that concern on, and the next one reads the new verdict.

## Restart required

```text
orion-mind, after the merge and with Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: UNVERIFIED live. It cannot be seen until a review says stop, which may never happen.
- Mitigation: the tests cover the read on a real Postgres and the exact line in Prime's frame.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5327
