## Summary

- Swing B thin slice: `dig project open|list|close`, `orion_project` table, wall gate (socket + `DOCKER_HOST` must name the door), max 3 active, kill switch `ORION_DIG_PROJECT_ENABLED` (shipped on).
- Organ `projects` + intention stub `project_step` (exempt emit/read until step turns).
- issue #4441 deferred: `/mnt/orion-fcc` stays out of `HOST_WRITE_PREFIXES` until Juniper decides (issue #4440); unreviewed new rows fail CI.
- D1 design (proposal only): `docs/superpowers/specs/2026-12-06-orion-postgres-per-service-roles-d1-design.md`.
- Safe-sandbox arc status line updated (A1+A3+A2+A4+D2+D3+D4 live; B and D1 open).
- CI follow-up: dig help cap 5500, abilities catalog `project`, seam plant names no longer collide with real `project_step`.

## Outcome moved

Orion can open a project folder behind the wall in code and tests. Live open after deploy remains UNVERIFIED (`orion_project` absent until migrate+grant+governor rebuild; issue #4478). issue #4441 still open (path not policed until decide).

## Decisions locked (Orion review)

- **Max-3 active is Python-only in this PR.** Accepted thin-slice behavior. Store-level enforcement (trigger / slot table — a partial unique index cannot express ≤3 active) is deferred until before any unattended opener (issue #4462 slice 2 / prime `project_step` that opens projects). Concurrent `dig project open` can beat the count-then-insert window; known and owned. Migration carries no cap — only `idx_orion_project_status`.
- **Live write path:** wall/cap/happy-path unit tests use `MemoryStore`. `PsqlStore` is covered by connection close/commit tests with a fake runner; real Postgres open remains UNVERIFIED until issue #4478.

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
- `services/orion-sql-db/manual_migration_orion_project_v1.sql`: `orion_project` DDL only (auto-apply)
- `scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql`: hand grant SELECT+INSERT+UPDATE
- `orion/dig/project.py`, `orion/dig/__main__.py`, `orion/dig/tests/test_project.py`
- `orion/prime/intention_sources/project_step.py`, `orion/prime/intention.py`
- `config/integration/organs.yaml` (exemptions point at issue #4462 slice 2)
- `services/orion-docker-door/app/door.py` (comment only: `/mnt/orion-fcc` stays out of `HOST_WRITE_PREFIXES`)
- `services/orion-docker-door/tests/test_door.py` (writable `/mnt/orion-fcc` still passes until issue #4440)
- `services/orion-harness-governor/.env_example` + compose env for kill switch / projects root
- `docs/pr-reports/2026-12-06-swing-b-projects-sandbox.md`: this report

## Schema / bus / API changes

- Added: table `orion_project`; dig CLI `project open|list|close`
- Removed: none
- Renamed: none
- Behavior changed: none for host_reach — issue #4441 prefix still deferred (issue #4440)
- Compatibility notes: temporary `GRANT INSERT, UPDATE` on `orion_project` to `orion_readonly` until D1 (hand file, not migration)

## Env/config changes

- Added keys: `ORION_DIG_PROJECT_ENABLED`, `ORION_PROJECTS_ROOT` (governor `.env_example` + compose)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (orion-harness-governor)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-harness-governor`
- skipped keys requiring operator action: hand-apply grant SQL after merge (see Restart)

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
  - Fix: deferred (issue #4440); prefix not in this PR; door comment + pass-list note only
  - Evidence: `HOST_WRITE_PREFIXES` unchanged vs main for `/mnt/orion-fcc`
- Finding (Orion Q2–3): migration bundled DO/GRANT disagreed with hand grant file; DO/GRANT would be refused by auto-apply
  - Fix: migration is DDL only; hand file grants SELECT+INSERT+UPDATE; host `docker exec` apply is Juniper's merge step
  - Evidence: `test_migration_ddl_is_auto_apply_allowlisted`; grant script comments
- Finding (Orion Q6): no workdir containment; close called wall_gate and discarded it
  - Fix: `assert_workdir_under_root` on open; close status-only (no fake wall gate)
  - Evidence: new containment + close tests
- Finding (Orion Q1): kill switch / projects root missing from live governor env
  - Fix: compose wires both keys (defaults match `.env_example`); land on governor rebuild after merge
  - Evidence: `services/orion-harness-governor/docker-compose.yml`
- Finding (Orion Q11): exemptions had no follow-up issue ref
  - Fix: organs.yaml exemptions point at issue #4462 slice 2
  - Evidence: `config/integration/organs.yaml` projects organ
- Finding (Orion NO QUESTIONS note): max-3 decision lived only in chat; `PsqlStore` used `with conn` (commits, never closes); cap/wall tests only hit MemoryStore
  - Fix: decision locked in this PR report; `_run` always closes; fake-runner close/commit tests
  - Evidence: “Decisions locked”; `test_psql_store_closes_connection_*`

## Restart required

```bash
# From clean primary main after merge (Juniper / deploy path only):
# 1. DDL auto-applies via apply_post_pull_migrations.py (or by hand):
#    docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
#      < services/orion-sql-db/manual_migration_orion_project_v1.sql
# 2. Hand grant (not auto-applied) from the host — A1 wall blocks Orion's door path, not host docker:
#    docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
#      < scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql
# 3. Rebuild/restart governor (picks ORION_DIG_PROJECT_* + dig code)
#    via scripts/safe_docker_build.sh from primary main — not from this worktree.
# Kill switch: set ORION_DIG_PROJECT_ENABLED=false in governor .env and restart.
```

## Risks / concerns

- Severity: medium (security visibility)
- Concern: issue #4441 still open — writable `/mnt/orion-fcc` invisible to host-reach until Juniper decides (issue #4440).
- Mitigation: tracked; do not ship unreviewed decided rows.

- Severity: low
- Concern: `orion_readonly` can INSERT/UPDATE `orion_project` until D1.
- Mitigation: table-scoped grant; D1 design calls out retirement.

- Severity: info
- Concern: Live open UNVERIFIED; catalog advertises the ability before proof. Cap/wall tests are MemoryStore-only; PsqlStore close path is unit-tested with a fake runner, not live Postgres.
- Mitigation: issue #4478 verify-live; acceptance is unit wall refusal until then.

- Severity: low
- Concern: max-3 is Python count-then-insert with no DB constraint (race window).
- Mitigation: decision locked above; store enforcement before unattended openers (issue #4462).

- Severity: medium (durability)
- Concern: no backup job found for `/mnt/orion-fcc`.
- Mitigation: issue #4475 (needs-juniper).

## Issues opened / closed

- Opened earlier: issue #4457 (census panel should name which host)
- Opened this round: issue #4475 (backup), issue #4476 (prune), issue #4477 (external wall attest), issue #4478 (live catalog verify)
- Existing: issue #4441 / issue #4440 host-reach decide; issue #4462 ends organ exemptions (slice 2)
- Closed: none (Swing B / D1 remain open until live proof / D1 build)

## PR link

(parent opens draft PR)
