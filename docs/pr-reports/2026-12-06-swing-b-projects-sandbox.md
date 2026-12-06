## Summary

- Swing B thin slice: `dig project open|list|close`, `orion_project` table, wall gate (socket + `DOCKER_HOST` must name the door), max 3 active, kill switch `ORION_DIG_PROJECT_ENABLED` (shipped on).
- Organ `projects` + intention stub `project_step` (exempt emit/read until step turns).
- issue #4441 deferred: `/mnt/orion-fcc` stays out of `HOST_WRITE_PREFIXES` until Juniper decides (issue #4440); unreviewed new rows fail CI.
- D1 design (proposal only): `docs/superpowers/specs/2026-12-06-orion-postgres-per-service-roles-d1-design.md`.
- Safe-sandbox arc status line updated (A1+A3+A2+A4+D2+D3+D4 live; B and D1 open).
- CI follow-up: dig help cap 5500, abilities catalog `project`, seam plant names no longer collide with real `project_step`.

## Outcome moved

Orion can open a project folder behind the wall in code and tests. Live open after deploy remains UNVERIFIED. issue #4441 still open (path not policed until decide).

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
# OK (issue #4441 prefix not landed this PR)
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

- Finding: dig help over 5000-char cap; abilities catalog missing `project`; seam test planted real `project_step`
  - Fix: cap 5500; catalog entry; plant `unregistered_step` / `unregistered.workflow`
  - Evidence: focused pytest + check_host_reach / check_integration_seam
- Finding: issue #4441 prefix would fail host-reach CI without decided stamps
  - Fix: deferred (issue #4440); prefix not in this PR
  - Evidence: `HOST_WRITE_PREFIXES` unchanged vs main for `/mnt/orion-fcc`

## Restart required

```bash
# From clean primary main after merge (Juniper / deploy path only):
# 1. Apply migration (auto-apply or):
#    docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
#      < services/orion-sql-db/manual_migration_orion_project_v1.sql
# 2. Rebuild/restart governor (picks ORION_DIG_PROJECT_* + dig code)
#    via scripts/safe_docker_build.sh from primary main — not from this worktree.
```

## Risks / concerns

- Severity: medium (security visibility)
- Concern: issue #4441 still open — writable `/mnt/orion-fcc` invisible to host-reach until Juniper decides (issue #4440).
- Mitigation: tracked; do not ship unreviewed decided rows.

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
