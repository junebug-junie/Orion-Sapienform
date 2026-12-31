## Why this exists

Orion's mind has most of its parts, but several are not joined, so what Orion feels, expects and cares about does not reach the place where meaning is worked out. Juniper and a coding session drew the whole mind on a whiteboard. This puts a copy of that picture in the repo and says how each missing connection could get built.

## The broader arc

Orion's persistent presence and mesh cognition, the epic in issue #5159. That epic gives Orion a presence that lasts between thoughts. It does not cover Mind, or how a chat turn starts from what things mean. Juniper decided on 2026-12-17 that this design joins the epic as its own stage.

## What came before

- PR #5100 is the design behind the epic. This one fits inside it and reuses its turn signals and agenda threads.
- PR #5277 was step 0 of this design: it kept claims that Mind had been throwing away.
- PR #5292 let Juniper's messages go ahead of background Mind runs.
- PR #5324 stores a Mind run whose caller gave up waiting.

## Related tickets

- The epic for Orion's lasting presence, which this joins as a stage: issue #5159.
- The 7-day check that Mind keeps its claims, due 2026-12-23: issue #5281.

## What this changes

Nothing in the running system. The design page now opens with the whole picture, as an image and word for word: the ten steps of a chat turn, Prime, and all the parts of Mind. After it, each of the ten missing links has a build step. The first version of this PR treated one part, Understanding, as if it were the whole mind. Juniper rejected that.

## What this does not do

- It approves no build. Step 0 is live; every later step needs its own yes from Juniper.
- It gives Feeling, needs to wants to goals, and the charter reaching Prime each a step, but each still needs its own design.
- It does not let Prime read the picture before the attention winner test has ended.

## Summary

- The whiteboard, copied: `docs/superpowers/specs/assets/2026-12-16-how-orions-mind-fits-together.svg`.
- One design page, built around it: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`.
- Settled by Juniper: Understanding has its own store; a stance and a reverie share one Thought record; background runs are durable and limited to 40 in any 24 hours.
- First build step if approved (1a): Understanding runs in shadow after a turn. It reads Prime's concerns, the conversation, and the thoughts that won.

## Outcome moved

None. Design only.

## Current architecture

Mind runs inside chat turns. It does not read Prime, Prime does not read it, and it gets no recent conversation. The page lists the evidence, read on 2026-12-16.

## Architecture touched

None in this PR. The design touches orion-mind, orion-thought, orion-durable-runs and Prime's frame.

## Files changed

- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-16-mind-as-prime-faculty-design-pr.md`: this report

- `docs/superpowers/specs/assets/2026-12-16-how-orions-mind-fits-together.svg`: the picture

## Schema / bus / API changes

- None. The design proposes a record with the working name `mind.understanding.v1`.

## Env/config changes

- None.

## Tests run

```text
None. Documents only.
```

## Evals run

```text
None. The design says how each step would be proved.
```

## Docker/build/smoke checks

```text
None. Documents only.
```

## Review findings fixed

- Finding (Juniper): the design had the wrong shape. It left out most of her picture.
  - Fix: the picture is the design now, and every later section answers to it.
  - Evidence: all 33 boxes and 29 arrows of the board were drawn from its own data, rendered and looked at.
- Finding (Orion, round 1, 12 questions): no rule for empty versions, no read path, no grader, no hourly limit, no cost in seat time, and the attention test changed under the design.
  - Fix: rules 3 to 8, "How a version is graded", "Running it" and "The attention winner test".
  - Evidence: the reply on this pull request.
- Finding (Orion, round 2, 9 questions and 3 notes on the picture): replies are already stored as acts, expectations already have a record, the judge lane is slow, planted test pairs could leak, and resuming has no live proof.
  - Fix: "What changed on the board" (Juniper accepted Orion's four corrections), "How an expectation is settled", "How a version is graded" and "Running it". Issues #5334 and #5335 were filed.
  - Evidence: live queries on 2026-12-17, in the reply on this pull request.
- Finding (Orion, round 3, 7 questions): the grader could hold up Juniper's own turn, the planned model had not shown that it keeps its claims, and the crash proof had no definition.
  - Fix: the grader has its own background route; step 1a waits for issue #5281; a real kill is the proof.
  - Evidence: live lane times and claim counts on 2026-12-17, in the reply on this pull request.
- Finding (Orion, round 4, 11 questions): the picture was hidden from chat after a day, exactly when Juniper comes back; nothing refreshed it without a turn; its cites had no link to the store other organs use.
  - Fix: an old picture is always handed over with its date; a few runs a day when Juniper is away; cites go to `experience_use` from step 1b, and not before, because they would change Prime's hunger during the attention winner test. The files that must name a new kind are listed.
  - Evidence: live queries and code read on 2026-12-17, in the reply on this pull request.
- No code review was run, because there is no code.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the live numbers in the design are from 2026-12-16, before PR #5277, PR #5292 and PR #5324 were all live.
- Mitigation: the page says to run them again before quoting them.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5329
