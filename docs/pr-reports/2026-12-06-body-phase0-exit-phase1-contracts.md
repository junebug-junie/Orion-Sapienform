# PR report: body Phase 0 drafts + Phase 1 contracts

## Summary

- Drafted E_STOP latch design (STBY drive-cut, Pi+outbox powered) and battery fit/allowance options in `docs/hardware/orion-body-wiring.md`; both still need Juniper on issue #4449 / issue #4448.
- Added Phase 1 physical-body schemas (`PhysicalBodyStateV1`, ActionRequest, Command, Outcome, ControlOwner), registry + `orion:physical_body:state` channel.
- Registered organ `physical_body` (not cabinet `body`) with emit/read exemptions until Phase 4 adapters.
- Control-owner precedence helper + Hermes declared Atlas facts (no new PartKind) + ActVerb/ActSignal Phase 4 draft doc.
- Tests for contracts, control ownership, and declared Atlas honesty.

## Outcome moved

Phase 1 thin contracts exist and are CI-checked. Phase 0 decisions applied 2026-12-06: E_STOP Option A decided (latch still not_fitted — issue #4449 open); battery Option B allowance in force (issue #4448 closable). Voltages still UNVERIFIED.

## Current architecture

Hermes has wiring inventory, v1.2 firmware, and `orion-body-runtime` serial listen. No PhysicalBodyState bus contract, no `physical_body` organ, no E_STOP latch, battery `not_fitted`.

## Architecture touched

- Schemas / registry / bus channel for physical body state
- Integration organ registry (`physical_body`)
- Body Atlas declared facts helper
- Embodiment control-owner pure contract
- Hardware wiring doc Phase 0 decision drafts
- Firmware README E_STOP note (no flash)

## Files changed

- `orion/schemas/physical_body.py`: Phase 1 contracts
- `orion/schemas/registry.py`: dual-map registration
- `orion/bus/channels.yaml`: `orion:physical_body:state`
- `config/integration/organs.yaml`: `physical_body` organ + exemptions
- `orion/embodiment/physical_body_control.py`: mode/owner precedence
- `orion/body_atlas/physical_body_declared.py`: Hermes declared facts
- `orion/schemas/tests/test_physical_body_contract.py`: contract tests
- `orion/body_atlas/tests/test_physical_body_declared.py`: Atlas honesty tests
- `docs/hardware/orion-body-wiring.md`: E_STOP + battery decision drafts; drive-vs-Pi cut table
- `firmware/orion-body-uno/README.md`: E_STOP STBY note
- `docs/superpowers/specs/2026-12-06-physical-body-actverb-actsignal-draft.md`: Phase 4 vocabulary draft
- `docs/pr-reports/2026-12-06-body-phase0-exit-phase1-contracts.md`: this report

## Schema / bus / API changes

- Added: `PhysicalBodyStateV1`, `PhysicalBodyActionRequestV1`, `PhysicalBodyCommandV1`, `PhysicalBodyOutcomeV1`, `PhysicalBodyControlOwnerV1`
- Added channel: `orion:physical_body:state` (experimental; live publish Phase 2)
- Removed: none
- Renamed: none
- Behavior changed: none live; no producer publishes yet
- Compatibility notes: distinct from AI Town `orion:embodiment:*`; ActVerb/ActSignal Literals unchanged

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/schemas/tests/test_physical_body_contract.py \
  orion/body_atlas/tests/test_physical_body_declared.py -q -p no:cacheprovider
→ 11 passed

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py
→ OK (2 new exemptions for physical_body; reviewer-visible)
```

## Evals run

```text
No eval harness for physical-body contracts yet (Phase 1 schemas only).
```

## Docker/build/smoke checks

```text
No Docker deploy. No Hermes flash. Live body publish UNVERIFIED.
```

## Review findings fixed

- Finding: risk of inventing voltages / claiming Phase 0 exit
  - Fix: wiring drafts mark UNVERIFIED; draft allowance not in force; no invented meter numbers
  - Evidence: wiring §3 / §5 / §7
- Finding: keyword cathedral via new PartKind
  - Fix: Atlas uses existing kinds + typed facts
  - Evidence: `physical_body_declared.py` + test
- Finding: joining cabinet `body` organ
  - Fix: new `physical_body` organ with explicit comment
  - Evidence: `organs.yaml`

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: high (Phase 0 still open)
- Concern: E_STOP latch not fitted; attended-only `m` remains mandatory (issue #4449)
- Mitigation: drafts + confusion-protocol ask for Juniper; no unattended path unlocked
- Severity: medium
- Concern: battery allowance draft not signed (issue #4448); voltages UNVERIFIED
- Mitigation: default exploration-without-telemetry stays false until she signs Option B or fits sense
- Severity: low
- Concern: state channel registered with no live producer yet
- Mitigation: channel description + organ exemptions; Phase 2 publish is explicit next work
- Issues opened this session: none (deferred items already tracked as issue #4448 / issue #4449)
- Issues closed this session: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4543
