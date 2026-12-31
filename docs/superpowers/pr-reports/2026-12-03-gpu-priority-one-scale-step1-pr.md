## Summary

- Step 1 of the one-scale GPU priority design (PR #4253): one module owns the priority list and market-rule helpers.
- Every family in `families.yaml` now declares `priority:` beside `tier:`; AI Town and Zelda co-play keep `bids: open`; day letter is `bids: never` (Juniper Q2 default on issue #4414).
- Juniper took the design defaults on this same PR (issues #4414 / #4305 closed): six former disagreements placed, allowlist cleared, system holds get an independent H6 clock (`system_max_hold_sec`).
- A green CI gate refuses illegal priority/bids pairs, verb `family:` / `tier:` drift vs `families.yaml`, hand-copied multi-word priority tuples, and `DISAGREEMENT_ALLOWLIST` growth vs `origin/main`.
- The three hand-copied priority tables (town-hold stop set, turn skip set, pool `PRIORITIES` / `SHEDDABLE`) import from `scale.py`.

## Outcome moved

Drift between tier and priority can no longer grow quietly. CI fails on a new disagreement allowlist entry, an illegal priority/bids pair, a verb whose family is missing or whose tier disagrees with the family, a second hand-copied priority tuple, or a `gpu_pool.yaml` priorities list that disagrees with `scale.py`.

## Current architecture

Two lists described who goes first on the GPUs: physiology `tier` (0/1/2) for the body-economy market, and pool `priority` for the seat queue. They never read each other. Priority words were also hand-copied in town-hold, cortex-orch, and the pool config.

## Architecture touched

- New: `orion/physiology/scale.py` (single source for order, rules, pinned sets).
- Config: `config/physiology/families.yaml` gains declarative `priority:` / rare `bids:`; three new rows (`turn`, `autonomic`, `orion_day.letter`).
- Gate: `scripts/check_priority_one_scale.py` on static gates next to verb physiology (now also opens verb YAML).
- Import-only wiring in gpu-pool config/shed/scheduler, prediction town-hold, cortex-orch physiology bid.
- Pool H6: independent `background_max_hold_sec` and `system_max_hold_sec` (issue #4305 / Orion r3).

## Files changed

- `orion/physiology/scale.py`: new scale module.
- `orion/physiology/tests/test_scale.py`: pin tests for sets and rules.
- `config/physiology/families.yaml`: `priority:` on all families; placements for former #4414 six; three new rows.
- `scripts/check_priority_one_scale.py`, `tests/test_check_priority_one_scale.py`: CI gate + verb/tier/growth fixtures.
- `.github/workflows/orion-static-gates.yml`: register the gate.
- `orion/gpu_pool/config.py`, `shed.py`, `scheduler.py`, `tests/test_scheduler_holds.py`: scale imports + independent system H6 lever.
- `config/gpu_pool.yaml`: comments for both H6 knobs.
- `config/integration/organs.yaml`: homes for `turn` / `autonomic` / `orion_day.letter`.
- `services/orion-prediction/app/town_hold.py`, `services/orion-cortex-orch/app/physiology_bid.py`: import pinned sets.
- `docs/superpowers/plans/2026-12-03-gpu-priority-one-scale-step1.md`: implementation plan.

## Schema / bus / API changes

- Added: none at runtime (FamilyConfig still ignores `priority` / `bids` YAML keys).
- Removed: none.
- Renamed: none.
- Behavior changed (after Juniper took the design defaults on this same PR):
  - Market: `durable.pr_field_note`, `compactor.digest`, `curiosity.compaction` moved tier 1 → 2.
  - Pool H6: system-priority holds use `system_max_hold_sec` (default 9000 s, independent of background). Seat queue order from producers is still their hard-coded literals until Steps 3–5.
- Compatibility notes: `priority` / `bids` YAML keys are allowed by the loader but not yet stored on `FamilyConfig`; the gate is their consumer until the market cutover. Declared `priority:` is CI-only until Step 4's `want_family` writer.

## Env/config changes

- Added keys: none (both H6 defaults live in `Defaults` code; yaml keys stay out until every reader is deployed).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: n/a.
- skipped keys requiring operator action: none.

## Tests run

```text
python3 scripts/check_priority_one_scale.py
  -> OK (growth check skipped on first landing: script absent on origin/main;
     planted growth fixture proves the red path)

pytest tests/test_check_priority_one_scale.py orion/physiology/tests/test_scale.py -q
pytest orion/gpu_pool/tests/test_scheduler_holds.py -q
```

## Evals run

```text
None. Step 1 is config + CI only; market replay is acceptance check 6 at later cutovers.
```

## Docker/build/smoke checks

```text
None for the gate. gpu-pool must deploy from main before issue #4418 (H6 system census) can close.
```

## Review findings fixed

- Finding: growth check used strict superset, so swapping one allowlist name for another stayed green.
  - Fix: fail when `current - origin/main` is non-empty for `DISAGREEMENT_ALLOWLIST`. Bids exceptions may still grow with juniper + ref (design).
  - Evidence: `_growth_errors`; planted fixture `test_growth_check_flags_new_allowlist_name`.
- Finding: allowlist name with no family row passed.
  - Fix: `_orphan_allowlist_entries` + `test_orphan_allowlist_entry_fails`.
- Finding (Orion r3): one H6 lever for two populations.
  - Fix: `system_max_hold_sec` independent of `background_max_hold_sec`; `test_system_h6_can_roll_back_without_disabling_background`.
- Finding (Orion r3): verb family / tier not compared to `families.yaml`.
  - Fix: `_verb_family_errors` in the one-scale gate; unknown-family and tier-mismatch fixtures.
- Finding (Orion r3): PR report still said six families stay on the allowlist.
  - Fix: this report rewrite; allowlist is empty after Juniper's defaults.

## Restart required

```text
gpu-pool restart/deploy after merge for H6 system clock to take effect. Gate-only paths need no restart.
```

## Risks / concerns

- Severity: medium for H6 on first deploy (never fired in 90 days; seven closed system leases already >9000 s).
- Concern: declared `priority:` is not yet true at the seat until Steps 3–5; Orion must keep describing seat from `gpu_pool_events` until Step 4.
- Mitigation: independent `system_max_hold_sec=None` rollback; verify-live issue #4418; dig declared-vs-seat follow-up issue #4419.
- Issues opened / closed on this PR: #4414 closed, #4305 closed, #4417 (pinned sets), #4418 (verify-live H6 system), #4419 (dig declared vs seat).
- Related open: #4286 (read grant), #4217 (priority leak, owned elsewhere), #4248 (want_ledger.shadow).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4415
