# PR #4253: one scale for who goes first on the GPUs (design)

## Summary

- Design only: one priority per kind of work, declared once in `config/physiology/families.yaml`; the market's tier is derived from it.
- Spec: `docs/superpowers/specs/2026-12-02-gpu-priority-one-scale-design.md` (rev 4).
- One comment fix in `services/orion-durable-runs/app/run_acts.py`: the round-up is tier 1, not "tier 2, design default". Merged with main's new measurement comment on the same line.
- Juniper's open design questions (Missing questions 1 to 6) stay open.

## Outcome moved

No runtime change. The design names where each priority is declared and read, and the gates that keep one list.

## Current architecture

See the spec's "Current architecture" section.

## Architecture touched

None at runtime. A comment in `run_acts.py`.

## Files changed

- `docs/superpowers/specs/2026-12-02-gpu-priority-one-scale-design.md`: the design.
- `services/orion-durable-runs/app/run_acts.py`: comment only.
- `docs/superpowers/pr-reports/2026-12-02-gpu-priority-one-scale-pr.md`: this report.

## Schema / bus / API changes

- Added: none (proposed in the spec: `GpuLeaseRequestV1.priority_source`, `families.yaml` `priority:`, `bids:`, `durable_workflows:`).
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: none.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
Docs only. git diff --check: clean.
```

## Evals run

```text
Live replay for Orion r3 question 2 (scratch script, not committed): real orion.physiology.choice.tier1_reserved_share
on 15 days of grammar_acts (3,974 closed acts) and the latest physiology_state lane budgets, 2026-12-03 01:27 UTC,
with and without the five priority-only rows (added at rev 3's tiers as the hard case).
agent 0.1577 -> 0.1577; fast 0.0004 -> 0.0004; agent-gpu2, chat, kev, world 0 -> 0; agent-deep, diffusion, experiment budget 0.
0 acts and 0 wants (14 d) carry the five names.
```

## Docker/build/smoke checks

```text
None: docs only.
```

## Review findings fixed

- Finding (Orion r3 Q1): the gate allowlisted which families may carry `bids:` but did not refuse an odd priority-by-bids pair (`system` + `open`).
  - Fix: `LEGAL_PAIRS` table in `scale.py`; the gate refuses every other pair; each exception entry carries `juniper: <date>` and `ref:`.
  - Evidence: spec, proposed change 1 and 8.
- Finding (Orion r3 Q2): `weighted: false` does not keep a tier 1 row out of `tier1_reserved_share` or the floor; `choice.py` never reads `weighted`.
  - Fix: priority-only rows carry `bids: never` (out of weights, reserved share and floor by construction). Check 6 replays at the step 3 cutover per lane.
  - Evidence: live replay above; share unchanged on every lane.
- Finding (Orion r3 Q3): the `priority_family_missing` fallback was only in a log line and in `durable_admission_runs`, which Orion's read role cannot read.
  - Fix: `priority_source` on the hold request, copied into the `granted` event detail in `gpu_pool_events`; new check 9 gates on 0 fallbacks for 7 days before producers drop literals and before step 5.
  - Evidence: `orion_readonly` has SELECT on `gpu_pool_events` only (information_schema.role_table_grants, 2026-12-03).
- Finding (review subagent): the spec said `acquire_hold` already re-asks without new fields; it re-asks only for `want_*` (`orion/gpu_pool/client.py:380-381`).
  - Fix: step 3a widens the re-ask to a named list of optional fields including `priority_source`, with a unit test.
  - Evidence: spec, proposed change 4, marker bullet.
- Finding (review subagent): an `urgent` durable run would read as a fallback and reset check 9's clock.
  - Fix: `urgent` runs send `priority_source = lift`; check 9 excludes `lift` and `urgent`/`starved` grants.
  - Evidence: spec, acceptance check 9.
- Finding (review subagent): the pair table let priority-only `never` rows skip Juniper's line while the gate required it for every `bids:` entry.
  - Fix: one rule: both exception columns need a dated Juniper line; the five rows use this PR as `ref` and are signed at step 3.
  - Evidence: spec, proposed change 1 and 8.
- Finding (review subagent): the spec said two families carry `bids:` "today"; no family does, and the parser does not read it.
  - Fix: worded "after step 1"; parser change listed under files to touch.
  - Evidence: `orion/physiology/families.py:50`.
- Finding (review subagent): `run_acts.py:183-189` was the wrong range after the merge; check 9's clock started at 3a (pool only); replay said 15 days vs the function's 14.
  - Fix: `run_acts.py:186-195`; clock starts at step 3b; replay names the 14-day lookback. Re-grant copy of the marker marked UNVERIFIED with its own test.
  - Evidence: spec diff.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low.
- Concern: the design's live numbers age; every acceptance check re-reads them at its step.
- Mitigation: each check names its query and clock.
- Issues: #4217 (leak, owned by fix/gpu-priority-leak), #4248, #4286, #4305 referenced; none opened or closed in rev 4.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4253
