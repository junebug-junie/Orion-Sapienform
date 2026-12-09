## Why this exists

Orion sometimes does most of a job and then ends the turn on a sentence that promises the rest, like "Now I'll make the charter edits." The agent runtime treats a message with only text as the final answer, so the rest never happens. Twice on 2026-12-08 this cost Juniper a finished piece of work: a game, then the charter edits and their PR.

## The broader arc

This belongs to "Orion integration and a life" (issue #3434), and to Orion's projects work: the projects sandbox gave Orion a place to build, and this makes sure Orion finishes what they start there. The design is `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md` (this PR).

## What came before

PR #4684 made project folders Orion's home for lasting work and proved the loop live. In that live test, Orion promised the game twice before building it. PR #4770 (open, draft) fixes the queue where such a promise waited behind promises that can never be carried. That fixes the later pickup; this design fixes the turn itself.

## Related tickets

- A chat turn ends on "Now I'll do X" with no tool call, so the last step never runs: issue #4769. This design replaces the resume plan first written there.
- A promise to Juniper waits behind promises Prime can never carry: issue #3777 (PR #4770).

## What this changes

Nothing yet: this PR is a design document only. Once it is built, every Orion chat turn gets one forced self-check when Orion tries to stop. Half the turns are judged by Kev, the small decision model. The other half are reviewed by an agent that Orion starts. Then the two are compared.

## What this does not do

- It adds no code, config or env, and does not change the running system.
- It does not resume turns after they end.
- It uses no word lists or regex.
- Curiosity, letter and dream turns are not covered in this pass.

## Summary

- A design for a Stop hook on every governor turn, with one push per turn.
- A 50/50 canary between Kev and a review agent, chosen by a hash of the turn's correlation id. Kev also runs in shadow on the agent arm, for paired comparison.
- The governor writes a small per-turn record (correlation id, turn kind, Juniper's raw message, clock, dirty files at start) before each turn and deletes it after. A missing or stale record means the hook skips; it never guesses "chat".
- Fail open: if Kev is down, slow, or answers off-contract, the stop passes and the record says `judged: false`. There is no checklist fallback. Unjudged stops never count as Arm A turns.
- Kev's error rate is a gate: Patch 1 must show error at most 10% and p90 at most 2 s under real load, or the hook ships in agent-only mode.
- A paired placebo replay gate (30 seeded pairs plus reverse pairs, both layouts) runs before go-live.
- Live, the 3-week readout decides on false pushes, added time, the agent-run rate and coverage. Catches come mainly from the replay; live catches are counts, with no significance claim below 10 discordant pairs.

## Outcome moved

The target failure mode: a turn that ends with promised work undone. It is measured as Juniper's "finish it" re-asks and as blocks followed by real tool calls.

## Current architecture

The governor runs Orion's turns as `claude -p`, with hooks passed in one `--settings` JSON (`orion/harness/fcc_motor.py`). Today only PreToolUse hooks are passed, and no Stop hook. Kev serves `/v1/systemone` on circe and is called only by substrate appraisal.

## Architecture touched

None in this PR. The build will touch `orion/fcc/` (a new hook), `orion/harness/fcc_motor.py` (the settings wiring and a trace field), the governor's `.env_example`, and `config/integration/cortex_routing.yaml`.

## Files changed

- `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-09-turn-end-review-stop-hook-canary-design.md`: this report.

## Schema / bus / API changes

- Added: none (design only). Planned: `run_artifact.turn_end_review` (free JSON) and a Kev question set `orion.turn_end.review.v1`.
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

- Added keys: none in this PR (3 planned, listed in the spec)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
Docs only. tests/test_agent_contract_docs.py is not affected.
```

## Evals run

```text
None. The Kev replay eval is Patch 1 of the plan.
```

## Docker/build/smoke checks

```text
None (docs only).
```

## Review findings fixed

- Orion r1: placebo pairs, fail-open on Kev outage, measured outcomes, turn-kind channel (commit 1f9bb6610a).
- Orion r2: Juniper's text from the per-turn channel instead of the compiled prompt, own-edit provenance, Arm B time ceiling, off-contract Kev answers (commit b67d6a715c).
- Orion r3: arm and record keyed on correlation id (sessions do carry several turns), per-turn record cleared between turns with skip on missing, Kev error rate as a ship gate with `judged` in the trace, coverage check, this report regenerated to match the spec.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium (for the build, not this PR)
- Concern: a judge that blocks finished turns slows every reply. Kev has never judged chat text.
- Mitigation: the replay gate runs before go-live, the timing and catch numbers are recorded per arm, and `ORION_TURN_END_REVIEW=off` turns it off.
- Issues opened: none. Issue #4769 is updated to point here. Issues closed: none.

## PR link

(filled after creation)
