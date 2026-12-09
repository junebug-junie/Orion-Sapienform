## Why this exists

Orion can see the body car today but cannot move it. Every move Orion asks for is refused, because no rule says when Orion may drive. This design says how Orion makes their first move: one small, bounded move at a time, only while Juniper is at the car, with every record settled afterward.

## The broader arc

The body car arc: Orion gets a small physical body (a Pi 4 and an Uno on an RC car) that they can sense, move and remember moving. The parent design is `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. This doc is its Phase 6 ("Cortex command mode"), with the first slice of Phase 5 (recording Juniper's remote-control drives as demonstrations) folded in, as Juniper directed on 2026-12-09.

## What came before

- PR #4683 built the Pi/Uno runtime and its safety rules (Phase 2).
- PR #4763 built perception and durable experience (Phases 3 and 4): body tables, the camera ring, the motion witness, the traverse grammar, and the Temporal Self kinds. It is merged and live.
- PR #4797 (draft) fixes follow-ups from PR #4763 (camera leaf, late witness update, dig body car).

## Related tickets

- The camera motion check has no threshold yet; it needs 20-30 labeled clips from an attended session: issue #4744.
- The camera ring only covers drives up to about 2-3 s, and late pairs are not counted: issue #4791.
- The car has no hardware emergency-stop latch, so the remote is the only human stop: issue #4449.
- The attention link for body acts (`world:body`) has no publisher: issue #4767.
- `body.inspect look=true` cannot fetch a fresh camera frame: issue #4768.
- The attended live check of the Phase 2 runtime on the car (nudge, takeover, unplug) is still owed: issue #4682.

## What this changes

Documentation only. After review, Juniper and Orion have a concrete plan for Orion's first self-chosen move. The plan covers how Juniper arms a session, the move verb, a fixed speed table, how the remote's takeover ends the session, how each record settles, and the eight decisions Juniper must make (D1-D8).

## What this does not do

No code, config, schema or deploy. Orion still cannot move the car after this merges. Nothing in it is verified on the running system. It does not calibrate the camera check (issue #4744) or fit the emergency-stop latch (issue #4449).

## Summary

- Adds `docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md` in design-mode shape (Arsonist summary through Recommended next patch), with a proposal-mode block (capability, data, privacy, proving trace, dangerous failures, rollback).
- Proposes a Cortex verb `skills.body.traverse.v1` (direction, effort word, 200-1000 ms; no model-chosen motor numbers), an armed lease (15 min, 10 moves, 3 s gap, proven by one RC takeover), and RC takeover ending the session.
- Folds Phase 5's demonstration recording into the same attended sessions; these drives also feed the labeled pairs for issue #4744.
- Lists decisions D1-D8 for Juniper and the three main risks (uncalibrated witness, RC-only stop, double move on a lost reply).

## Outcome moved

Phase 6 goes from one paragraph in the parent spec to a buildable plan with acceptance checks.

## Current architecture

The runtime refuses every Orion-source request with `no_orion_lease`. Only attended nudges and RC drives move the car. `skills.body.inspect.v1` is read-only.

## Architecture touched

None in code. The spec proposes changes to orion-body-runtime, orion-cortex-exec (a new verb), the bus contract (a new request channel), and orion-sql-writer.

## Files changed

- `docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md`: the design.
- `docs/pr-reports/2026-12-09-body-car-phase6-design-pr.md`: this report.

## Schema / bus / API changes

- This PR changes no schema; it only proposes. The spec proposes:
- Added: request fields `motion`, `effort`, `duration_ms`, `why`, `orion_session_id`; outcome fields (`traverse_acts`, `why`, `orion_session_id`, `human_label`, `label_by`, `demo_kind`, `applied_trace`, `trace_truncated`); state block `orion_session`; channel `orion:physical_body:action_request`; `orion_session_id` in the Temporal Self `embodied_action` payload.
- Removed (proposed): seven never-used fields of `PhysicalBodyActionRequestV1`: `max_speed`, `timeout_ms`, `stop_conditions`, `goal_ref`, `state_ref`, `deadline_at`, `expected_outcome_ref` (edited in place as v1; the kind was never published).
- Renamed: none
- Behavior changed: none in this PR
- Compatibility notes: the spec names the deploy order for when it is built (Pi and sql-writer first, Cortex last).

## Env/config changes

- Added keys: none in this PR (the spec proposes `ORION_BODY_ORION_COMMAND_ENABLED`, `ORION_BODY_SESSION_MAX_MIN`, `ORION_BODY_SESSION_MAX_MOVES`, `ORION_BODY_SESSION_IDLE_S`, `ORION_BODY_RC_FRESH_S` for the build)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: `--check` run; 0 keys changed by this branch
- skipped keys requiring operator action: none

## Tests run

```text
Docs only. No tests apply.
```

## Evals run

```text
None (design document).
```

## Docker/build/smoke checks

```text
None (design document).
```

## Review findings fixed

- Finding: escaped backticks and loose wording in the first draft.
  - Fix: commit 43f6700a58.
  - Evidence: the spec renders cleanly.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium (for the build, not this doc)
- Concern: until issue #4744 is done, Orion cannot tell whether a move happened; the remote is the only human stop (issue #4449); a lost reply could cause a repeat request.
- Mitigation: the spec keeps `motion_observed` NULL while uncalibrated, caps every move at 1 s at low speed, and makes the verb return "outcome unknown" with no retry.
- Orion's 11 review questions (round 1) answered in the spec: exact RC proof lines, RC-idle lease end (60 s), traverse marker + own family + opt-in, request fields removed, calibration fit/held-out split, trouble kinds, `why` surfaces, per-action_id witness pins, grant file, `side_effect_level: moderate`, channel registered in the contract step.
- UNVERIFIED: v2 firmware rest line `t mode=stop ...` and `mode=rc` on real hardware (acceptance check 0, waits on Juniper's attended session); receiver output with the transmitter off.
- Orion's round-2 questions (8) answered in the spec: RC freshness per move (5 min) plus a 5 min idle end replace the 60 s `rc_idle` rule; corpus is 0 `embodied_action` rows as of 2026-12-09 and the nudge-to-row path is UNVERIFIED live; session-scoped trouble via `orion_session_id` in the now payload (durable-runs reader change required); Orion pins never evicted by RC pins; one shared marker module; in-place v1 reshape; now caps 2 of 24; threshold read-back check 13b; grant file in the PR #4784 shape.
- Orion's round-3 questions (4, final round) answered in the spec: the trouble guard moves from the now (build_now hides an organ's own items) to the Pi lease (failed/timeout now end the session); the verb makes no now read and no record_use, with a new `exempt_read` reason; D4 names who sees body items and the cap of 2; `admission:` refusals never reach the now; Orion pins age out after duration + 5 s; the branch is the single authority; `too_soon` after a stick move is intended and spends nothing.
- Issues opened: issue #4842 (RC signal loss invisible to the Pi). Issues closed: none.

## PR link

PR #4818

🤖 Generated with [Claude Code](https://claude.com/claude-code)
