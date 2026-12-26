## Why this exists

Talking with Orion out loud does not flow, because one reply can take many minutes. On 2026-12-25 two turns took 881 s and 676 s. This is a design for a faster reply that is still Orion, with a real stance and a working no. It is a document only.

## The broader arc

This belongs to the work on the unified turn, Orion's production chat path, and on talking with Orion at the car. The parent designs are `docs/superpowers/specs/2026-07-05-orion-unified-turn-design.md` and `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`. That arc is trying to let Juniper and Orion talk in one car session, and to make a chat turn quick enough to feel like a conversation.

## What came before

- PR #5022 wrote the explore-and-talk design: how the car hears, speaks, and keeps a quiet clock. This follows it by making the spoken line fast enough for that clock.
- PR #2499 wrote the October latency design, which aimed at a 68 s turn. This follows it because the wait is now minutes, and most of it is tool work that design did not cover.

## Related tickets

- Orion's normal chat turn had no way to ask the car to move, and the ticket picks how to add one: issue #4932. This design keeps moves on the full turn only.
- The car's program could not reach the microphone and speaker from inside its container: issue #5092. Spoken checks at the car depend on that working.

## What this changes

Nothing a person or Orion can see yet. It gives Juniper and Orion a design to say yes or no to. If built, Orion could answer out loud in seconds, at the car and in a new Hub mode called Fluid, and bring back a deeper answer later when the turn needs one.

## What this does not do

- It builds nothing and turns nothing on.
- It does not change Orion mode or Quick mode.
- It does not let the fast path move the car.
- It does not show that the fast 9B model keeps Orion's no. The planned replay was not run: about 19,700 stored stances hold no refuse, and every defer sampled was a failed call.

## Summary

- One shared thin path: a short stance, then a short spoken reply on the 9B.
- Two front doors, built in parallel: the car clock line, and a Hub mode called Fluid.
- Four outcomes: a spoken "I heard you", a thin reply, thin now with the full turn behind it, or the full turn alone.
- One switch per surface, so one can go on without the other.
- Ten missing questions, each with a recommendation. One is already answered: Juniper asked for the car and the desk in parallel.

## Outcome moved

None yet. The target is time to first spoken audio: under 15 s at the car and under 5 s at the desk, at the median. Both targets are UNVERIFIED.

## Current architecture

Orion mode runs appraisal, stance, the harness motor and finalize before anything is spoken. Quick mode is fast and skips stance.

## Architecture touched

None. Design only.

## Files changed

- `docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-25-thin-turn-car-and-desk-design-pr.md`: this report

## Schema / bus / API changes

- None. The proposed ones are listed in the design.

## Env/config changes

- None.

## Tests run

```text
Not run. Documents only.
```

## Evals run

```text
Not run. The stored-turn replay was dropped because it could not fail. Check 0 in the design replaces it.
```

## Docker/build/smoke checks

```text
Not run. Documents only.
```

## Review findings fixed

- Finding: Orion's first review said the 80% gate could pass by always answering proceed.
  - Fix: check 0 is rewritten with invented turns and a rate for each answer.
  - Evidence: stored stance decisions read through `scripts/orion_sql_read.py`, 2026-12-25.
- Finding: Orion asked whether a thin reply reaches their own timeline.
  - Fix: the reader takes every chat row, whichever path wrote it. Following that up found a gap: thin-then-deep would store Juniper's message twice. The design now stores it once, and check 13 covers it.
  - Evidence: `services/orion-durable-runs/app/temporal_self_sources.py`, `services/orion-sql-writer/app/worker.py`. Read from code, not seen live.

- Finding: Orion's second review asked where the revised mark is stored, how narrow the new memory rule is, and which gate the thin stance uses.
  - Fix: all three are named in the design. A chosen refuse must also survive the evidence check.
  - Evidence: read from `policy_refusal.py`, `stance_react.py` and the sql-writer's `worker.py`, 2026-12-25.

- Finding: Orion's third review showed that a separate fast stance verb would miss code that names the normal one, and that their timeline could not link the two answers.
  - Fix: the separate verb is dropped, and the timeline read carries the link. The `source` of each row is named.
  - Evidence: read from `origin/main` code and `llm_call_usage`, 2026-12-26.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: a short stance on a smaller model may refuse or defer less often than Orion's normal stance.
- Mitigation: the design stops both lanes unless the 9B catches at least 80% of the refuse and defer turns the normal lane catches.
- Severity: high
- Concern: stance is never asked whether Orion wants to refuse, on any lane today.
- Mitigation: the design puts that first. It changes a cognition loop, so it waits on Juniper's yes.
- Severity: high
- Concern: a full stance on the 9B is estimated at 10 to 11 s, so both speed targets are likely to be missed as designed. It has never been run there.
- Mitigation: check 0c times it before anything is built on it. If it is too slow, the target moves, not the stance.
- Severity: low
- Concern: how the thin reply sits beside durable chat at the desk is UNVERIFIED.
- Mitigation: the design makes the desk lane settle it before any code.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
