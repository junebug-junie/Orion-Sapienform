## Why this exists

When Juniper writes, Orion runs a whole Mind pass before starting on the answer. Over the last 7 days the middle wait before the writer started was 62 s, and 126 s at p95. A shorter way was built on 2026-12-25 and left off. It had a fault that would have made it harmful. This repairs the fault, so that it can be turned on.

## The broader arc

"Mind as Prime's faculty": Orion keeps one standing picture of what is going on, and the parts of the mind start from it. Design: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. This is its step 2.

## What came before

- PR #5924 built this head start and shipped it off. This repairs it.
- PR #6018 let Prime read the same picture. It is live since 2026-12-29. The chat turn would be the picture's second reader.

## Related tickets

- The epic for Orion's lasting presence, which this design belongs to, is issue #5159. It stays open.

## What this changes

Nothing on the running system while the switch is off. Once it is on, Juniper's own turns start from the picture Orion already holds and Prime's current concerns, and do not wait for a Mind run.

- **The fault:** the step that builds the request took the picture and dropped it. With the switch on, a turn would have skipped Mind and got no picture either. It never happened live, because the switch was off.

## What this does not do

- It does not make chat fast. It can save at most the wait before the writer, about a minute. The middle time to a finished reply is 7 minutes.
- It does not touch Fluid's short turns, other people's turns, or Mind's work between turns.
- **It does not turn the switch on.** The order matters: this fix has to be live first, because the running code still drops the picture.
- It does not show that answers stay as good. That blind comparison is not built or run yet, and it comes before the switch goes on.

## Summary

- `build_stance_react_plan_request` in orion-thought now passes `head_start` on.
- A new test runs the real builder and the real prompt template, with only the client faked.
- `INTENT_HEAD_START_ENABLED` stays `false`. README and `.env_example` now name the comparison as a condition.

## Outcome moved

None yet. The number to move is the wait before the writer starts: median 62.4 s, p95 125.6 s (n=74, 7 days to 2026-12-29).

## Current architecture

orion-thought reads the picture from orion-durable-runs and Prime's block from Redis, then asks orion-cortex-exec for the stance.

## Architecture touched

orion-thought only.

## Files changed

- `services/orion-thought/app/bus_listener.py`: passes the head start on
- `services/orion-thought/.env_example`, `README.md`: what comes before the switch
- `services/orion-thought/tests/test_intent_head_start.py`: the test for the fault

## Schema / bus / API changes

None.

## Env/config changes

No key or value changes. One comment in `.env_example` changed.

## Tests run

```text
orion-thought, whole suite: 757 passed, 36 skipped in 40.07s
tests/test_intent_head_start.py: 32 passed
the same file without the one-line fix: 1 failed (KeyError: 'intent_head_start'), 31 passed
```

## Evals run

```text
Blind comparison of answers with and without the head start: NOT RUN
```

## Docker/build/smoke checks

```text
From inside the running orion-thought container, 30 reads each, 2026-12-29:
picture        median 40 ms, max 379 ms, all usable, about 2.7 h old
Prime's block  median 5 ms,  max 11 ms,  all ok
limit          1000 ms
Live code before this fix: forwards head_start = False
The stance prompt with the head-start part is in cortex-exec and cortex-exec-chat; POST /turns/live is in orion-mind.
```

## Review findings fixed

The code review has not run yet. It is owed before this is marked ready.

## Restart required

After the merge, with Juniper's yes: rebuild orion-thought. The switch stays off.

## Risks / concerns

- Severity: medium, only when the switch is on. An old claim in the picture could be given as news in a reply.
  - Mitigation: the prompt gives its age and says the message wins. The blind comparison comes first.

## PR link

This one.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
