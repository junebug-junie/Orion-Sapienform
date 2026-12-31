# PR: Body car Phase 3 + Phase 4 build specs

## Why this exists

The Hermes car now drives and reports its state, but Orion cannot remember a single drive, and the car's camera is unused. These two specs plan the next two phases of the body car: senses (Phase 3) and remembered experience (Phase 4).

## The broader arc

The physical embodiment design (docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md, §21) goes from safe hardware (Phases 0-2) to perception (3), durable experience (4), demonstrations (5), Orion-requested motion (6), situated curiosity (7) and constrained autonomy (8). This PR plans Phases 3 and 4 so one implementation PR can build both.

## What came before

PR #4683 built the Phase 2 runtime: firmware v2 sessions, the Pi daemon with its outbox, body state and outcomes on the bus, and the Hub Body chip. It was merged and deployed on Hermes on 2026-12-08, and an attended nudge was proven end to end. This PR plans the work that builds on that runtime.

## Related tickets

- Orion cannot read or remember the body yet; this is the Phase 4 read path (issue #4694).
- Drive attribution is a self-declared operator name until a Hub lease exists (issue #4511).
- With the bus address unset, the car looks the same as when it is off; Phase 4's `durable_lag` makes that visible (issue #4695).
- Live proofs on the car for Phase 2, some still open (issue #4682).
- Follow-ups from the Phase 2 review: firmware drift check, undrivable chip text, clock-offset alert (issue #4713).
- The E_STOP latch is not wired yet, so Phase 0 is not exited (issue #4449).

## What this changes

Nothing runs differently. Juniper and Orion get two reviewed build specs, with Juniper's four decisions recorded (she took the defaults on 2026-12-08), and a Phase 2 status update in the parent spec.

## What this does not do

It writes no code, adds no tables or channels, and deploys nothing. The car's camera and mic were not re-checked live (the car was off), so those hardware facts are UNVERIFIED.

## Summary
Two design specs for the next body car phases, plus a status update in the parent spec. No code.
- Phase 3 (senses): the car camera as Retina stream `orion-body`, a before/after frame witness for motion, and a read-only `body.inspect` Cortex verb.
- Phase 4 (experience): Postgres records for drives and body events with a durable ack to the Pi, two Temporal Self kinds under the `physical_body` organ, and the `traverse` verb with resolver-graded signals (learning in SHADOW until the witness is live).

## Outcome moved
Design only. The decisions that need Juniper are listed at the top of each spec's "Missing questions".

## Current architecture
See each spec's "Current architecture" (facts from code, 2026-12-08).

## Architecture touched
Docs only.

## Files changed
- docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md (new)
- docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md (new)
- docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md (Phase 2 status line)
- docs/superpowers/pr-reports/2026-12-08-body-car-phase3-4-specs-pr.md (this report)

## Schema / bus / API changes
None in this PR. Proposed in the specs.

## Env/config changes
None.

## Tests run
Doc-only; repo doc tests via CI.

## Evals run
None (design).

## Docker/build/smoke checks
None (design).

## Review findings fixed
Orion reviews the specs; answers are posted on the PR.

## Restart required
None.

## Risks / concerns
- The Hermes camera was not re-checked live on 2026-12-08 (car powered down): UNVERIFIED that it still enumerates.
- The Phase 4 exit as written needs an Orion-initiated drive, which only Phase 6 can produce. The spec proposes moving that half of the exit (decision D1).
- Issues opened: none. Issues referenced: #4682, #4449, #4694, #4695, #4511, #4485.

## PR link
https://github.com/junebug-junie/Orion-Sapienform/pull/4737
