## Why this exists

A car act is supposed to answer a target called `world:body`, and nothing publishes that target, so the link never fires. The attention contest has one slot for what Orion turns toward. A session at the car is not that kind of thing. If the session has to win the slot, talk loses it. If talk wins, the move has nowhere to stamp.

## The broader arc

The body car arc: Orion has a car body and can ask for one small move while Juniper is there. The parent plan is `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Phase 7 is embodied attention: keep a session in mind while talk continues. This pull request is the design spike that phase requires before any of that code. It also records Juniper's 2026-12-11 decision that this car will never have a battery meter.

## What came before

- PR #4447 wrote the wiring inventory and left battery as `not_fitted`.
- PR #4683 put the car runtime and body state on the bus.
- PR #4737 and PR #4763 added senses, the durable body record, and the grammar slot that names `world:body` with no publisher.
- PR #4818 designed Phase 6, one bounded move inside a session Juniper arms.
- PR #4941 built that move path. PR #4960 let a chat turn ask for the move. PR #4964 made the Hub read the car's real answer.

## Related tickets

- The grammar binds car acts to `world:body`, and nothing publishes it, so a move never stamps that loop (issue #4767).
- Phase 0 asked for a battery meter or an allowance to go without one, and the allowance that closed it left exploration blocked (issue #4448). Juniper replaced that allowance on 2026-12-11: there will never be a meter.

## What this changes

A person can read the spike and the battery override. After this merges, the written plan says the car session is a hold beside the turn-toward winner, so Orion can talk during a session without either one erasing the other. The wiring note and the parent plan say exploration is allowed with no battery reading. Nothing on the running system changes. UNVERIFIED as a behavior, because this pull request is documents only.

## What this does not do

- It does not publish `world:body`, change the broadcast, or stamp a move.
- It does not let Orion drive while Juniper is away.
- It does not estimate watt-hours from motor speed.
- It does not build "go closer." The car cannot measure a place.
- It does not close the live move check (issue #4932).

## Summary

- New design: `docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md`.
- The car session is a hold on the attention broadcast, not a candidate in the turn-toward contest.
- A chat reply still stamps `world:chat` when chat won. A move stamps the hold.
- Battery: `not_fitted` stays. Exploration is allowed without a meter. Unattended drive stays locked.
- The 2026-12-06 "exploration stays blocked" sentence is kept as history and marked superseded.

## Outcome moved

The plan for the empty `world:body` slot changes from "someone has to win the one attention slot" to "talk and the session are both kept." The battery gate changes from "Phase 7 stays blocked" to "no meter, exploration may be designed."

## Current architecture

The broadcast has one selected loop. Car acts bind only when that winner is `world:body`. Chat replies bind only when that winner is `world:chat`. Nothing publishes `world:body`. Battery telemetry is `not_fitted`, and the 2026-12-06 allowance blocked optional exploration.

## Architecture touched

Documents only. No service, bus channel, schema, or config.

## Files changed

- `docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md`: the spike.
- `docs/hardware/orion-body-wiring.md`: 2026-12-11 allowance in force. The 2026-12-06 block is history.
- `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`: the same allowance under the battery lock.
- `docs/superpowers/pr-reports/2026-12-11-body-phase7-attention-spike-pr.md`: this report.

## Schema / bus / API changes

- Added: none in this pull request. The spike proposes three optional fields on the attention broadcast for a later patch.
- Removed: none
- Renamed: none
- Behavior changed: none on the running system
- Compatibility notes: the projection model rejects unknown keys. Hub validates the stored row and, on failure, keeps the turn but drops the broadcast. Thought validates the same row inside the stance request and, on failure, fails the turn. The later patch omits the three keys while the flag is off. Hub and thought are rebuilt before the flag turns on. Substrate-runtime writes the row. Sql-writer runs the act bind. The broadcast log is stopped (issue #5004), and that loop has to recover itself before the flag turns on.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
Docs only. No test run.
```

## Evals run

```text
No eval. This pull request does not change behavior.
```

## Docker/build/smoke checks

```text
No Docker. No service is rebuilt.
```

## Review findings fixed

- Finding: a 60 second stamp on `held_since` misses a log whose median gap is 94.2 seconds.
  - Fix: the body actor stamps the newest held row when `generated_at` is inside twice the measured median gap. The 60 second rule stays only as how long the worker keeps a hold through a missed reading.
  - Evidence: the spike's bind section. Median remeasured this turn: 94.2 seconds over 445 gaps on 2026-12-10.
- Finding: appending the hold onto `frame.open_loops` hands a fake 0.0 loop to coalition, stance, the self-model, retrieval, and the salience lookup.
  - Fix: the hold lives only on the three new fields. No salience is invented. The posterior flag stays off.
  - Evidence: the spike names those readers and acceptance checks 1 and 4.
- Finding: a stamp window defined as twice the live median cannot fail, and a stalled log would widen it.
  - Fix: the window is the setting `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC`, default 360. The bind reads the newest row only. It does not compute a median and it does not walk back to an older hold.
  - Evidence: the spike's bind section and the three flag gates. 360 covers the slowest gap cluster in issue #3456 (near 182 seconds) and refuses the current multi-hour stall.
- Finding: Hub and thought both validate the projection, so a new key breaks chat before the flag is on.
  - Fix: the writer omits the three keys while the flag is off. Hub and thought are rebuilt before the flag turns on. Hub's catch drops the broadcast and continues. Thought's catch fails the turn.
  - Evidence: `orion/hub/association.py` `build_hub_association_bundle`; `services/orion-thought/app/bus_listener.py` stance request validate.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: a later patch could still stuff the session into the one contest slot and erase talk. The spike says not to.
- Mitigation: the acceptance checks say the car id stays out of the turn-toward contest, and a chat reply and a move stamp different loops.
- Severity: low
- Concern: the parent plan still contains the old "exploration stays blocked" bullet, with the override underneath it. A reader who stops early can miss the override.
- Mitigation: the wiring doc puts the 2026-12-11 allowance first and marks the old one superseded. The spike states the same decision.
- Issues opened: issue #5004 (broadcast log stopped). Issues closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4986
