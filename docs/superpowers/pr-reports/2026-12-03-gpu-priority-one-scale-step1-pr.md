## Summary

- Step 1 of the one-scale GPU priority design (PR #4253): one module owns the priority list and market-rule helpers.
- Every family in `families.yaml` now declares `priority:` beside `tier:`; AI Town and Zelda co-play keep `bids: open`.
- A green CI gate freezes today's six tier/priority disagreements behind issue #4414.
- The three hand-copied priority tables (town-hold stop set, turn skip set, pool `PRIORITIES` / `SHEDDABLE`) import from `scale.py`. No queue order or market behaviour change.

## Outcome moved

Drift between tier and priority can no longer grow quietly. CI fails on a new disagreement, an illegal priority/bids pair, a second hand-copied priority tuple, or a `gpu_pool.yaml` priorities list that disagrees with `scale.py`.

## Current architecture

Two lists described who goes first on the GPUs: physiology `tier` (0/1/2) for the body-economy market, and pool `priority` for the seat queue. They never read each other. Priority words were also hand-copied in town-hold, cortex-orch, and the pool config.

## Architecture touched

- New: `orion/physiology/scale.py` (single source for order, rules, pinned sets).
- Config: `config/physiology/families.yaml` gains declarative `priority:` / rare `bids:`.
- Gate: `scripts/check_priority_one_scale.py` on static gates next to verb physiology.
- Import-only wiring in gpu-pool config/shed/scheduler, prediction town-hold, cortex-orch physiology bid.

## Files changed

- `orion/physiology/scale.py`: new scale module.
- `orion/physiology/tests/test_scale.py`: pin tests for sets and rules.
- `config/physiology/families.yaml`: `priority:` on all 49 families; `bids: open` on two.
- `scripts/check_priority_one_scale.py`, `tests/test_check_priority_one_scale.py`: CI gate.
- `.github/workflows/orion-static-gates.yml`: register the gate.
- `orion/gpu_pool/config.py`, `shed.py`, `scheduler.py`: import from scale.
- `services/orion-prediction/app/town_hold.py`, `services/orion-cortex-orch/app/physiology_bid.py`: import pinned sets.
- `docs/superpowers/plans/2026-12-03-gpu-priority-one-scale-step1.md`: implementation plan.

## Schema / bus / API changes

- Added: none at runtime (FamilyConfig still ignores `priority` / `bids` YAML keys).
- Removed: none.
- Renamed: none.
- Behavior changed (after Juniper took the design defaults on this same PR):
  - Market: `durable.pr_field_note`, `compactor.digest`, `curiosity.compaction` moved tier 1 → 2.
  - Pool H6: system-priority holds now share the 9000 s hold clock (issue #4305). Seat queue order from producers is still their hard-coded literals until Steps 3–5.
- Compatibility notes: `priority` / `bids` YAML keys are allowed by the loader but not yet stored on `FamilyConfig`; the gate is their consumer until the market cutover.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: n/a.
- skipped keys requiring operator action: none.

## Tests run

```text
python3 scripts/check_priority_one_scale.py
  -> OK (growth check skipped: script absent on origin/main)

pytest tests/test_check_priority_one_scale.py orion/physiology/tests/test_scale.py -q
  -> 12 passed

pytest orion/gpu_pool/tests/test_perception_priority.py orion/gpu_pool/tests/test_starved_priority.py orion/gpu_pool/tests/test_config.py -q
  -> passed (Task 1)

pytest services/orion-cortex-orch/tests/test_physiology_shadow_bid.py -q
  -> 24 passed (Task 1, separate process)

pytest services/orion-prediction/tests/test_town_hold.py -q
  -> 39 passed (Task 1, separate process)
```

## Evals run

```text
None. Step 1 is config + CI only; market replay is acceptance check 6 at later cutovers.
```

## Docker/build/smoke checks

```text
None. No runtime image behaviour change; deploy not required for the gate to protect main.
```

## Review findings fixed

- Finding: growth check used strict superset, so swapping one allowlist name for another stayed green.
  - Fix: fail when `current - origin/main` is non-empty for `DISAGREEMENT_ALLOWLIST`. Bids exceptions may still grow with juniper + ref (design).
  - Evidence: `_growth_errors` in `scripts/check_priority_one_scale.py`; commit after Task 3 review.
- Finding: allowlist name with no family row passed.
  - Fix: `_orphan_allowlist_entries` + `test_orphan_allowlist_entry_fails`.
  - Evidence: same commit.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low for runtime; medium for unfinished decisions.
- Concern: six families stay on the disagreement allowlist until Juniper answers issue #4414 (Missing question 1). Missing questions 2–6 and issues #4305 / #4286 / #4217 remain for later steps.
- Mitigation: gate refuses new disagreement entries; Step 2 is one-line edits that shrink the allowlist.
- Issues opened: #4414.
- Related open: #4305 (system hold limit), #4286 (read grant), #4217 (priority leak, owned elsewhere), #4248 (want_ledger.shadow).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4415
