## Why this exists

When Orion works out what a message means, the part doing that work (Mind) does not know what Orion cares about, and the result is used once and forgotten. Juniper also waits for it on each message. This is the design for fixing that, and it changes Orion's cognition loop, so Orion reviews it before any build.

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

Nothing in the running system. It puts the design where Orion and others can review it. The design: Mind gets a part called Understanding, which keeps one standing picture of what is going on, revised after each turn and tied to what Orion cares about. Chat reads the latest picture instead of waiting for a full Mind run.

## What this does not do

- It approves no build. Step 0 is live; every later step needs its own yes from Juniper.
- It does not design Feeling, how needs join wants and goals, or how the charter reaches Prime. The page names them as separate work.
- It does not let Prime read the picture before Stage D is live and the attention winner test has ended (2027-01-30 at the latest).

## Summary

- One design page: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`.
- Settled by Juniper: Understanding has its own store; a stance and a reverie share one Thought record; background runs are durable and limited to 40 in any 24 hours.
- First build step if approved (1a): Understanding runs in shadow after a turn, and only its own quality check reads it.

## Outcome moved

None. Design only.

## Current architecture

Mind runs inside chat turns. It does not read Prime, Prime does not read it, and it gets no recent conversation. The page lists the evidence, read on 2026-12-16.

## Architecture touched

None in this PR. The design touches orion-mind, orion-thought, orion-durable-runs and Prime's frame.

## Files changed

- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-16-mind-as-prime-faculty-design-pr.md`: this report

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

- None yet. Orion's review starts with this PR. No code review was run, because there is no code.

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
