# PR: Body car Phase 3 + Phase 4 build specs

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
