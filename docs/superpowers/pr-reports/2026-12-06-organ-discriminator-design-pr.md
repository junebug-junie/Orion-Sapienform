## Summary

- Proposal-mode design for a real organ discriminator (cadence residual + stability/min + half-span + leave-one-out).
- Rank 1 remains NOT an organ; Φ keeps heartbeat seats until the gate passes.

## Outcome moved

Design artifact only. No runtime change.

## Current architecture

Mode stability + min clause already in `whole_body_structure.py` / replay; still insufficient alone (cadence base rate ~85%).

## Architecture touched

None (docs).

## Files changed

- `docs/superpowers/specs/2026-12-06-organ-discriminator-design.md`
- `docs/superpowers/pr-reports/2026-12-06-organ-discriminator-design-pr.md`

## Schema / bus / API changes

- none (proposed offline helpers only; no live schema in O1)

## Env/config changes

- none

## Tests run

```text
docs only
```

## Evals run

```text
none
```

## Docker/build/smoke checks

```text
none
```

## Review findings fixed

- none yet

## Restart required

```text
No restart required.
```

## Risks / concerns

- **Severity:** low. **Concern:** defaults on the four missing questions need Juniper OK before O1 code. **Mitigation:** proposal PR; no implementation until sign-off.
- **Issues opened:** none.
- **Issues updated:** will comment on #3296 / #3931 after PR opens.

## PR link

(filled after open)
