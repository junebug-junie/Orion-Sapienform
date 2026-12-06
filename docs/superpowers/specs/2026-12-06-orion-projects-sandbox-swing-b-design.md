# Swing B: projects are the sandbox (thin first slice)

Status: DESIGN for implementation in the same PR. Builds on `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` Swing B (~lines 109–119). Prefer those choices over older Part C CLI shape in `2026-11-15-orion-integration-and-a-life-design.md` when they conflict.
Date: 2026-12-06.
Related: issue #3428 (parked until guardrails), issue #4230 (wall gate), issue #4441 (`/mnt/orion-fcc` write-prefix hole), issue #4440 (who may stamp `decided`).

## Arsonist summary

Orion can open a project only when the Docker wall is up. A project is a folder under `/mnt/orion-fcc/projects/<id>`, a row in `orion_project`, and (later) normal governor turns. This thin slice ships `dig project open|list|close`, the table, the wall gate, and organ registration stubs. Issue #4441 (`HOST_WRITE_PREFIXES` += `/mnt/orion-fcc`) waits on issue #4440 — shipping it unreviewed fails CI. Live open after deploy is UNVERIFIED until Orion actually opens one.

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

Ship this thin slice. After merge + migrate + governor env sync: Orion opens one project (live proof). Then wire project steps as governor turns (emit `project_step`, read the now, intention adapter for real).
