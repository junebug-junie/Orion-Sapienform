## Summary

- Swing B thin slice: `dig project open|list|close`, `orion_project` table, wall gate (socket + `DOCKER_HOST` must name the door), max 3 active, kill switch `ORION_DIG_PROJECT_ENABLED` (shipped on).
- Organ `projects` + intention stub `project_step` (exempt emit/read until step turns).
- issue #4441 thin slice: `/mnt/orion-fcc` added to `HOST_WRITE_PREFIXES`; governor + durable-runs writable binds newly registered **unreviewed** (issue #4440 — no agent `decided_by: Juniper` stamp).
- D1 design (proposal only): `docs/superpowers/specs/2026-12-06-orion-postgres-per-service-roles-d1-design.md`.
- Safe-sandbox arc status line updated (A1+A3+A2+A4+D2+D3+D4 live; B and D1 open).

## Outcome moved

Orion can open a project folder behind the wall in code and tests. Live open after deploy remains UNVERIFIED. Host-reach census can finally see writable `/mnt/orion-fcc` binds (issue #4441), waiting on Juniper’s decide (issue #4440).

## Current architecture

No `orion_project`, no `dig project`, wall already live. Dig lasting writes were mostly files; dig reads Postgres as `orion_readonly`. Governor mounts `/mnt/orion-fcc` writable; Hub `:ro`. `HOST_WRITE_PREFIXES` omitted `/mnt/orion-fcc`, so those writable binds were invisible to D2/D3.

## Architecture touched

- Dig CLI (`orion/dig/project.py`)
- SQL migration (`orion_project`)
- Integration organ registry + intention stub
- Docker door host-reach prefixes + registry
- Governor env kill switch / projects root
- Design docs (Swing B + D1)

## Files changed

- `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-design.md`: Swing B design
- `docs/superpowers/specs/2026-12-06-orion-postgres-per-service-roles-d1-design.md`: D1 proposal
- `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`: status line
- `services/orion-sql-db/manual_migration_orion_project_v1.sql`: table + grants
- `orion/dig/project.py`, `orion/dig/__main__.py`, `orion/dig/tests/test_project.py`
- `orion/prime/intention_sources/project_step.py`, `orion/prime/intention.py`
- `config/integration/organs.yaml`
- `services/orion-docker-door/app/door.py`, `services/orion-docker-door/tests/test_door.py`
- `config/integration/host_reach.yaml`
- `services/orion-harness-governor/.env_example`
- `docs/pr-reports/2026-12-06-swing-b-projects-sandbox.md`: this report

## Schema / bus / API changes

- Added: table `orion_project`; dig CLI `project open|list|close`
- Removed: none
- Renamed: none
- Behavior changed: `host_reach` flags writable binds under `/mnt/orion-fcc`
- Compatibility notes: temporary `GRANT INSERT, UPDATE` on `orion_project` to `orion_readonly` until D1

## Env/config changes

- Added keys: `ORION_DIG_PROJECT_ENABLED`, `ORION_PROJECTS_ROOT` (governor)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (orion-harness-governor)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-harness-governor`
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/dig/tests/test_project.py \
  orion/dig/tests/test_record.py \
  services/orion-docker-door/tests/test_door.py::test_host_reach_refuses \
  services/orion-docker-door/tests/test_door.py::test_host_reach_passes_ordinary_organs -q
# project+record+door host_reach cases: passed (56 door parametrized + project suite)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py
# OK (18 organs; … 2 intention adapters …); 2 new exemptions listed for reviewer

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_host_reach.py
# FAIL (expected until Juniper decides):
#   - 24 unreviewed > ceiling 22
#   - NEW unreviewed writable:/mnt/orion-fcc (governor)
#   - NEW unreviewed writable:/mnt/orion-fcc/self (durable-runs)
```

## Evals run

```text
No new eval harness for dig project; unit tests cover wall refusal, max-3, happy path.
```

## Docker/build/smoke checks

```text
Not deployed (worktree). Live dig project open: UNVERIFIED until migrate + governor env + Orion opens one.
```

## Review findings fixed

- Finding: HOST_WRITE_PREFIXES also flags durable-runs `/mnt/orion-fcc/self`
  - Fix: registered `writable:/mnt/orion-fcc/self` unreviewed beside governor
  - Evidence: `check_host_reach.py` names both NEW unreviewed entries

## Restart required

```bash
# From clean primary main after merge (Juniper / deploy path only):
# 1. Apply migration (auto-apply or):
#    docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
#      < services/orion-sql-db/manual_migration_orion_project_v1.sql
# 2. Rebuild/restart governor (picks ORION_DIG_PROJECT_* + dig code) and docker-door (HOST_WRITE_PREFIXES)
#    via scripts/safe_docker_build.sh from primary main — not from this worktree.
```

## Risks / concerns

- Severity: medium (CI)
- Concern: `check_host_reach` fails until Juniper decides the two new writable `/mnt/orion-fcc*` entries (issue #4440 / issue #4441). Ceiling must also drop or entries must become decided.
- Mitigation: leave unreviewed per instruction; PR cannot stamp `decided_by: Juniper`.

- Severity: low
- Concern: `orion_readonly` can INSERT/UPDATE `orion_project` until D1.
- Mitigation: table-scoped grant; D1 design calls out retirement.

- Severity: info
- Concern: Live open UNVERIFIED.
- Mitigation: acceptance is the socket-present unit refusal; live proof after deploy.

## Issues opened / closed

- Opened: issue #4457 (census panel should name which host)
- Existing: issue #4441 / issue #4440 already track host-reach decide
- Closed: none (Swing B / D1 remain open until live proof / D1 build)

## PR link

(parent opens draft PR)
