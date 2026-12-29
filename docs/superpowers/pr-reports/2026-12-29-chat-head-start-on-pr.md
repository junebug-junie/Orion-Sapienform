## Why this exists

When Juniper writes, Orion runs a whole Mind pass before starting on the answer. Over the last 7 days the middle wait before the writer started was 62 s, and 126 s at p95. A shorter way was built on 2026-12-25 and left off. This turns it on by default, and repairs a fault that would have made it harmful.

## The broader arc

"Mind as Prime's faculty": Orion keeps one standing picture of what is going on, and the parts of the mind start from it. Design: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. This is its step 2.

## What came before

- PR #5924 built this head start and shipped it off. This turns it on.
- PR #6018 let Prime read the same picture. It is live since 2026-12-29. This gives the picture its second reader, the chat turn.

## Related tickets

- The epic for Orion's lasting presence, which this design belongs to, is issue #5159. It stays open.

## What this changes

- On Juniper's own turns, Orion starts from the picture they already hold and Prime's current concerns, and does not wait for a Mind run. If either is missing, old or slow, Mind runs as before and a stored row says why.
- **The fault:** the step that builds the request took the picture and dropped it. With the switch on, a turn would have skipped Mind and got no picture either. It never happened live, because the switch was off.

## What this does not do

- It does not make chat fast. It can save at most the wait before the writer, about a minute. The middle time to a finished reply is 7 minutes.
- It does not touch Fluid's short turns, other people's turns, or Mind's work between turns.
- It does not go live with a merge alone. The live `.env` still says `false`, on purpose, until the blind comparison is read.
- It does not show that answers stay as good. **That comparison is not built or run yet, and it comes before the switch goes on live.** This stays a draft until then.

## Summary

- `build_stance_react_plan_request` in orion-thought now passes `head_start` on.
- A new test runs the real builder and the real prompt template, with only the client faked.
- `INTENT_HEAD_START_ENABLED` defaults to `true` in `settings.py` and `.env_example`. README and comments follow.

## Outcome moved

None yet. The number to move is the wait before the writer starts: median 62.4 s, p95 125.6 s (n=74, 7 days to 2026-12-29).

## Current architecture

orion-thought reads the picture from orion-durable-runs and Prime's block from Redis, then asks orion-cortex-exec for the stance.

## Architecture touched

orion-thought only.

## Files changed

- `services/orion-thought/app/bus_listener.py`: passes the head start on
- `services/orion-thought/app/settings.py`, `.env_example`, `README.md`: on by default
- `services/orion-thought/tests/test_intent_head_start.py`: the default, and the test for the fault

## Schema / bus / API changes

None.

## Env/config changes

- Changed default: `INTENT_HEAD_START_ENABLED` false to true.
- Local `.env`: left at `false` until the comparison is read. Any restart of orion-thought would otherwise turn it on early.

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

After the merge and Juniper's yes: set the live key to `true`, then rebuild orion-thought.

## Risks / concerns

- Severity: medium. An old claim in the picture could be given as news in a reply.
  - Mitigation: the prompt gives its age and says the message wins. The blind comparison comes first.

## PR link

This one.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
