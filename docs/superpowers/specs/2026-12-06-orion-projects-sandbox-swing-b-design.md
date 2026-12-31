# Swing B: projects are the sandbox (thin first slice)

Status: Slice 1 LIVE (PR #4461 merged + deployed 2026-12-06; live open `proj_e71465730fc3`, issue #4478 closed). Slice 2 LIVE (PR #4520 + PR #4526 merged and deployed; first real Prime step 2026-12-08: `step_6bd466ca3bbf4c0e`, corr `50eefd8f-f98a-5166-8096-19ff4580f78c`, commit `93b4195` in `proj_ff75fc8a0158`, issue #4579). Builds on `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` Swing B (~lines 109–119). Prefer those choices over older Part C CLI shape in `2026-11-15-orion-integration-and-a-life-design.md` when they conflict.
Date: 2026-12-06 (status refresh 2026-12-06 handoff).
Related: issue #3428 (parked until guardrails), issue #4230 (wall gate), issue #4441 (`/mnt/orion-fcc` write-prefix hole), issue #4440 (who may stamp `decided`), issue #4462 (slice 2), issue #4475 (backup, needs-juniper), issue #4476 (prune closed folders), issue #4477 (wall attest outside governor).

## Arsonist summary

Orion can open a project only when the Docker wall is up. A project is a folder under `/mnt/orion-fcc/projects/<id>`, a row in `orion_project`, and (slice 2) normal governor turns. Slice 1 shipped `dig project open|list|close`, the table, the wall gate, and organ registration stubs. Live proof after deploy: open wrote `proj_e71465730fc3`, bad `DOCKER_HOST` refused, close flipped status. Issue #4441 (`HOST_WRITE_PREFIXES` += `/mnt/orion-fcc`) still waits on issue #4440.

## Current architecture

- Wall is live (A1+A3, PR #4411): governor has no Docker socket; `DOCKER_HOST=tcp://orion-athena-docker-door:2375`.
- `dig record` already reports `wall=on|off` from socket presence (`orion/dig/record.py` `wall_line`).
- No `orion_project` table. No `/mnt/orion-fcc/projects`. No `dig project`.
- Governor mounts `/mnt/orion-fcc` writable for the FCC sandbox and dig home. Hub mounts it read-only.
- `HOST_WRITE_PREFIXES` in `door.py` does not yet name `/mnt/orion-fcc`, so a writable bind there is invisible to the host-reach gate and census (issue #4441).
- Dig lasting writes today are mostly files under `$ORION_DIG_HOME`. Dig reads Postgres as `orion_readonly` over TCP (`ORION_MESH_EDGE_PG_DSN`).
- Intention adapters: one live module (`turn_promise`) under organ `intention`. Integration gate lists every module in `orion/prime/intention_sources/`.

## Missing questions

1. Who may stamp a new `host_reach.yaml` entry `decided` for the governor’s writable `/mnt/orion-fcc` after issue #4441? (issue #4440; leave unreviewed until Juniper decides.)
2. Should `orion_readonly` keep narrow INSERT/UPDATE on `orion_project` until D1, or should dig project wait on a write DSN / bus path? Default for this slice: narrow table grants on `orion_readonly`, retired by D1.

## Proposed schema / API changes

### Table `orion_project` (SAFE-SANDBOX shape)

| column | notes |
| --- | --- |
| `project_id` | text PK |
| `title` | text |
| `why` | Orion’s words |
| `status` | `active` \| `paused` \| `closed` |
| `workdir` | absolute path under `/mnt/orion-fcc/projects/` |
| `opened_at` | timestamptz |
| `closed_at` | timestamptz null |
| `last_step_corr` | text null |

Max 3 rows with `status = 'active'`. Migration additive; `GRANT SELECT, INSERT, UPDATE` to `orion_readonly` (temporary until D1); header `ORION-MIGRATION-REQUIRED-BY: orion-harness-governor`.

### CLI

```text
dig project open "<title>" --why "<why>"
dig project list
dig project close <project_id>
```

`open`: refuse if kill switch off; refuse if wall down (socket present **or** `DOCKER_HOST` does not name the door); refuse if 3 active; create `/mnt/orion-fcc/projects/<id>/`, `git init`, insert row.

### Wall gate

Reuse `record.wall_line` / socket check. Also require `DOCKER_HOST` to contain the door hostname (`orion-athena-docker-door`). Refuse `open` with a plain sentence when either check fails.

### Kill switch

`ORION_DIG_PROJECT_ENABLED` (default on). When off, every `dig project` subcommand refuses.

### Organ / intention stub

- Organ `projects` in `config/integration/organs.yaml`: `intention_sources: [project_step]`, `exempt_emit` + `exempt_read` (thin slice cannot emit or read the now yet).
- Stub `orion/prime/intention_sources/project_step.py` + `ADAPTERS` entry. Full step turns are the next patch.

### issue #4441 (deferred from this thin slice)

Adding `/mnt/orion-fcc` to `HOST_WRITE_PREFIXES` would newly flag governor `writable:/mnt/orion-fcc` and durable-runs `writable:/mnt/orion-fcc/self`. Those rows cannot be `decided` without Juniper (issue #4440), and unreviewed new rows fail `check_host_reach`. So this PR leaves the prefix out; issue #4441 stays open.

## Files likely to touch

- `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-design.md` (this)
- `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` (status line)
- `services/orion-sql-db/manual_migration_orion_project_v1.sql`
- `orion/dig/project.py`, `orion/dig/__main__.py`, `orion/dig/tests/test_project.py`
- `orion/prime/intention_sources/project_step.py`, `orion/prime/intention.py`
- `config/integration/organs.yaml`
- `services/orion-docker-door/app/door.py`, door tests, `config/integration/host_reach.yaml`
- `services/orion-harness-governor/.env_example`
- PR report under `docs/pr-reports/`

## Non-goals

- Project step turns, grading, hunger, pillar/cadence/stakes CLI from older Part C
- DurableWorkflowV1 `project_step` / TemporalSourceKind emit (next slice)
- Expanding D3 leftovers beyond the `/mnt/orion-fcc` write-prefix hole
- Answering issue #4440 or issue #4402
- Deploy / live open smoke

## Acceptance checks

1. Unit test: `dig project open` refuses when a Unix socket is present (wall down).
2. Unit test: open happy path with tmp root + mocked store; creates dir + `.git`; inserts row.
3. Unit test: fourth active open is refused.
4. `scripts/check_integration_seam.py` green with organ `projects` + stub adapter.
5. Door test: writable bind under `/mnt/orion-fcc` returns `writable:…`.
6. Spec status line names A1+A3+A2+A4+D2+D3+D4 live; B and D1 open.
7. Live `dig project open` after deploy: UNVERIFIED until Orion opens one.

## Proposal mode

| question | answer |
| --- | --- |
| **Capability** | Orion opens/lists/closes own project folders behind the Docker wall; max 3 active. |
| **Data** | Rows in `orion_project`; dirs under `/mnt/orion-fcc/projects/<id>` (git repos). No private Juniper data. |
| **Privacy** | Project text is Orion’s; dig home already holds similar lasting writes. Read via `orion_readonly` SELECT. |
| **Trace** | Row + folder + dig JSON result file; later steps use `last_step_corr` and commit hash artifacts. |
| **Dangerous failure** | Open while wall is down → host Docker. Mitigated by wall gate. Writable `/mnt/orion-fcc` already exists on the governor; #4441 makes it visible to the census. |
| **Rollback** | Kill switch off; drop organ stub; leave table (additive). Do not delete project folders without Juniper. |

## Recommended next patch

~~Ship this thin slice. After merge + migrate + governor env sync: Orion opens one project (live proof).~~ Done (PR #4461 + live `proj_e71465730fc3`).

**Slice 2 (issue #4462) — next.** Wire project steps as governor turns. Parent Swing B already names the experience kind and intention adapter; the gaps below need a thin design (or Juniper answers) before code:

1. **Per-turn folder.** `HARNESS_FCC_WORKSPACE` is process-wide today. Add optional `workdir` on `IntentionSourceV1` → carry brief → curiosity turn → `workspace` on `HarnessRunRequestV1`, accepted only under `/mnt/orion-fcc/projects/`. Deploy governor before Hub sends the field.
2. **Reuse `intention.carry`.** Do not add `DurableWorkflowV1.project_step` (parent's "if" clause). Experience kind `project_step` stays on organ `projects`.
3. **Step log table.** `last_step_corr` alone cannot feed a time-window chronicle reader. Additive `orion_project_step` (project_id, correlation_id, produced, artifact, closed_at) for `TemporalSourceKind.project_step`.
4. **Store max-3.** `active_slot` 1..3 + unique partial index (auto-apply-safe), plus advisory lock in `PsqlStore.insert`.
5. **Drop organ exemptions** once emit + `reads_now` with real `record_use` land.
6. **Open questions (confusion protocol):** who opens the `project:<id>` Prime concern; how `produced` closes when Hub only delivers `chat_thread` today (recommend step-log closer + `notes_only` = no chat ping).
