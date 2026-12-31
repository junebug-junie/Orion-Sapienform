## Summary

- Swing B slice 2 (issue #4462): project steps run as `intention.carry` turns with cwd = the project folder.
- Real `project_step` adapter; Prime tick auto-opens `project:<id>` concerns for active projects (Juniper A).
- Step closes via `orion_project_step` + commit hash (`notes_only`, no chat ping) (Juniper A).
- Experience: `TemporalSourceKind.project_step`; organ `projects` drops emit/read exemptions; `read_project_now` before order.
- Store-level max 3: `active_slot` 1..3 + unique partial index + advisory lock.

## Outcome moved

Orion can take on a project step in its folder, close it with a lasting-trace row, and have that row show up as experience. Live take-on after migrate+grant+deploy remains UNVERIFIED.

## Current architecture

Slice 1: dig open/list/close, `orion_project`, wall gate, Python max-3, stub adapter. Carry turns shared `HARNESS_FCC_WORKSPACE`. Hub delivered only `chat_thread`. No `project_step` kind.

## Architecture touched

- Intention schema + carry brief + curiosity turn + harness request workspace
- Dig project store (slots, step log, closer)
- Hub intention order/deliver (`notes_only` + now read)
- Prime concern opener + project-step act close
- Temporal-self sources / now / organs
- Migration v2 + hand grant for `orion_project_step`

## Files changed

- Design: `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-slice-2-design.md`; parent + Swing B status
- Schemas: `intention.py`, `durable_run.py`, `harness_finalize.py`, `temporal_self.py`
- `orion/dig/project.py`, `project_now.py`; migration v2; grant SQL
- `orion/prime/intention_sources/project_step.py`, `project_concerns.py`; mind `prime_loop.py`
- Hub `intention_order.py`, `curiosity_investigation.py`, `main.py`; durable-runs harness step/graph
- `orion/harness/runner.py`; `orion/temporal_self/sources.py`, `now.py`; `organs.yaml`
- Tests under dig/prime/hub/harness/temporal_self/mind

## Schema / bus / API changes

- Added: `IntentionSource.project_step`; optional `workdir` / harness `workspace`; table `orion_project_step`; column `active_slot`; `TemporalSourceKind.project_step`; deliver `step_produced`
- Removed: organ `projects` `exempt_emit` / `exempt_read`
- Compatibility: omit empty `workdir` on the wire; deploy governor before Hub sends workspace

## Env/config changes

- Added keys: none
- `.env_example` updated: no
- Operator: re-apply `scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql` after v2 (revoke insert/update from `orion_readonly`; Hub writes as the `RECALL_PG_DSN` user, `postgres` in `.env_example`)

## Tests run

```text
check_integration_seam: OK (37 source kinds)
pytest (hub intention_order, dig project/now, prime adapter/concerns, temporal sources, harness runner): 128 passed
pytest services/orion-mind/tests/test_prime_project_concerns.py: 3 passed
```

## Evals run

```text
No new eval harness; unit + seam cover adapter, closer, opener, experience kind.
```

## Docker/build/smoke checks

```text
Not deployed (worktree). Live project step: UNVERIFIED until migrate v2 + grant + governor then Hub/mind deploy + one take-on.
```

## Review findings fixed

- Finding: unread before-HEAD treated as empty → false produced
  - Fix: `git_head_status` + `before_known`; unread → produced 0 / `before head unread`
  - Evidence: `test_step_close_from_heads_and_record`
- Finding: settled concern reopened while intention still open
  - Fix: opener blocks on open intention `project:` refs
  - Evidence: `test_an_open_intention_for_the_project_blocks_a_new_concern`
- Finding: now read not called on order path
  - Fix: Hub `_read_project_now` before submit
  - Evidence: `test_order_reads_the_projects_now_before_a_project_step`

## Restart required

```bash
# From clean primary main after merge:
# 1) auto-apply manual_migration_orion_project_v2.sql, v3 (workdir), v4 (unique index)
# 2) hand-apply scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql
#    (orion_readonly SELECT only; the close uses RECALL_PG_DSN / postgres)
# 3) deploy governor FIRST (workspace field), then durable-runs, Hub, mind
```

## Risks

- Live path UNVERIFIED until one take-on writes `orion_project_step` and temporal-self shows it.
- Deploy order: governor before Hub or cwd stays the shared sandbox.
- Issues open / not closed here: issue #4462 (closes on merge), issue #4441, issue #4475, issue #4476, issue #4477; D1 / Swing C still open.
- Empty harness reply: no step row. The daily cap still counts that settled intention (`intentions.done`).

## Follow-ups

- Live smoke after deploy; close issue #4462 with evidence.
- Swing C next; then D1.
