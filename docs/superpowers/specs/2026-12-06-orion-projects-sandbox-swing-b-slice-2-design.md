# Swing B slice 2: project steps as governor turns

Status: LIVE (PR #4520 + PR #4526 merged and deployed). Acceptance 8 proven live: first real Prime step 2026-12-08: `step_6bd466ca3bbf4c0e`, corr `50eefd8f-f98a-5166-8096-19ff4580f78c`, commit `93b4195` in `proj_ff75fc8a0158`, issue #4579. Juniper answers 2026-12-06: (1) Prime tick auto-opens `project:<id>` concerns for active projects; (2) step closes via step-log + commit hash (`notes_only` = no chat ping). Builds on parent Swing B and slice-1 design `2026-12-06-orion-projects-sandbox-swing-b-design.md`.
Date: 2026-12-06.
Related: issue #4462, PR #4461 (slice 1 live).

## Arsonist summary

An active project becomes a Prime concern. Take-on runs one `intention.carry` turn whose shell cwd is the project folder. The step closes by writing `orion_project_step` (produced from whether HEAD moved / a commit exists). That row is experience (`TemporalSourceKind.project_step`). Organ `projects` loses its emit/read exemptions. Max 3 active is enforced in Postgres (`active_slot`).

## Current architecture

- Slice 1 live: dig open/list/close, `orion_project`, wall gate, Python max-3, stub `project_step` adapter that refuses.
- Carry path: Prime → Hub `intention_order` → `intention.carry` → Hub curiosity turn → `HarnessRunRequestV1` → FCC `workspace` from `HARNESS_FCC_WORKSPACE` only (no per-turn folder).
- Hub delivers only `chat_thread`; `notes_only` refused.
- No `project:` concern producer; no step log; no `TemporalSourceKind.project_step`.

## Missing questions

None remaining (Juniper A/A 2026-12-06).

## Proposed schema / API changes

1. `IntentionSource` += `project_step`. Optional `workdir` on `IntentionSourceV1`, `IntentionCarryBriefV1`, `CuriosityTurnRequestV1` (omit-when-none), `workspace` on `HarnessRunRequestV1`. Accept only under `/mnt/orion-fcc/projects/` (`assert_workdir_under_root`).
2. Table `orion_project_step`: `step_id` text PK, `project_id`, `correlation_id`, `produced` smallint 0|1, `artifact` text null (commit hash), `note` text null, `closed_at` timestamptz. Reader for `project_step` kind.
3. `orion_project.active_slot` smallint null; CHECK active ⇒ slot in 1..3; unique partial index on slot where active. Insert assigns free slot under advisory lock.
4. Adapter `fetch` reads active `orion_project`; `adapt` returns `IntentionSourceV1` (route `notes_only`, workdir=row.workdir); `take_on_refusal` only for missing/closed/kill-switch/wall-down.
5. After carry when source=`project_step`: compare HEAD before/after (or record new commit); write step row + `last_step_corr`; Prime act `produced` from that (not chat deliver). Deliver path for `notes_only`+`project_step` = success without ping when step row written.
6. Prime tick: for each active project with no open concern on `project:<id>`, open one (pending change). Cap still 3 active projects.
7. Organs: `temporal_sources: [project_step]`, `reads_now` module with real `record_use`; drop exemptions. Reuse `intention.carry` (no new DurableWorkflowV1).

## Files likely to touch

- This design; parent + Swing B status lines
- `orion/schemas/intention.py`, `durable_run.py`, `harness_finalize.py`, `temporal_self.py`
- `orion/prime/intention_sources/project_step.py`, Prime concern opener
- `orion/dig/project.py` (+ migration SQL for step + active_slot)
- Hub `intention_order.py`, curiosity turn copy; durable-runs harness step; `orion/harness/runner.py`
- `orion/temporal_self/sources.py`, `now.py`; durable-runs `temporal_self_sources.py`
- `config/integration/organs.yaml`; `reads_now` under projects organ path
- Tests listed in acceptance

## Non-goals

- Swing C (Hub agent → governor)
- D1 roles; issue #4441 host_reach stamp; backup/prune/attest tickets
- Part C pillar/cadence/stakes CLI
- New DurableWorkflowV1 `project_step`

## Acceptance checks

1. Adapter returns `IntentionSourceV1` for active row; refuses closed/missing.
2. Carry request / harness request carries workdir; outside projects root refused.
3. Runner uses request workspace as FCC cwd when set.
4. Fourth active insert fails at store (slot/unique), not only Python count.
5. Step close writes `orion_project_step` with produced 0|1; temporal adapter shapes event.
6. `check_integration_seam` green with no projects exemptions.
7. Unit test: Prime opener adds concern for active project lacking one.
8. Live smoke after deploy: UNVERIFIED until one take-on + step row visible.

## Recommended next patch

Implement this slice in `feat/swing-b-project-steps`; draft PR; Orion review; deploy governor before Hub sends `workspace`.
