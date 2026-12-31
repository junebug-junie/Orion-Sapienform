## Summary

- Swing B slice 1: `dig project open|list|close` opens project folders under `$ORION_DIG_HOME/projects/<id>/` (default `/mnt/orion-fcc/projects/`), `git init`, max 3 active, kill switch `ORION_DIG_PROJECT_ENABLED` (default on).
- Wall gate: open refuses unless Docker socket is absent and `DOCKER_HOST=tcp://orion-athena-docker-door:2375`.
- Bus → sql-writer mirror: channel `orion:dig:project`, table `orion_project`, `orion_readonly` SELECT grant, migration required-by sql-writer.
- Spec refresh: A2+A4/D3 marked live; Juniper answer #6 amended for standing-instruction agent stamps (issue #4440); D1 child design doc added with locked defaults.
- Tracking: issue #4462 for Swing B (slice 2 still open).

## Outcome moved

Orion can open durable project sandboxes behind the wall (folder + Postgres row). Project *steps* as governor turns remain slice 2.

## Current architecture

Projects were design-only. Dig lasting writes were mostly JSONL under `$ORION_DIG_HOME/self/`; dig Postgres reads used `orion_readonly`; dig bus publishes followed look/grammar patterns. No `orion_project` table.

## Architecture touched

- Dig CLI (`orion/dig`)
- Bus channel + schema registry
- sql-writer route/model/subscribe
- sql-db migration + readonly grant
- harness-governor env
- Design docs (parent + D1)

## Files changed

- `orion/dig/project.py`: wall gate, open/list/close, bus publish
- `orion/dig/tests/test_project.py`: wall, max-3, kill switch, git init, orphan cleanup
- `orion/dig/__main__.py`, `orion/dig/README.md`: CLI + docs
- `orion/schemas/orion_project.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`: contract
- `services/orion-sql-db/manual_migration_orion_project_v1.sql`: table
- `scripts/sql/2026-12-05_grant_orion_readonly_orion_project.sql`: SELECT grant
- `services/orion-sql-writer/app/models/orion_project.py` + worker/settings/`.env_example`: mirror
- `services/orion-harness-governor/docker-compose.yml` + `.env_example`: `ORION_DIG_PROJECT_ENABLED`
- `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`: status + #4440
- `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`: D1 design

## Schema / bus / API changes

- Added: `OrionProjectV1` / `orion.project.v1`, channel `orion:dig:project`, table `orion_project`
- Removed: none
- Renamed: none
- Behavior changed: none existing
- Compatibility notes: additive; dig project off via `ORION_DIG_PROJECT_ENABLED=false`

## Env/config changes

- Added keys: `ORION_DIG_PROJECT_ENABLED` (governor); `orion:dig:project` on sql-writer subscribe list
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (governor + sql-writer)
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys` governor; `--force-keys SQL_WRITER_SUBSCRIBE_CHANNELS` sql-writer)
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/dig/tests/test_project.py services/orion-sql-writer/tests/test_orion_project_sql_shape.py -q
15 passed
```

## Evals run

```text
No eval harness for dig project yet (slice 1 unit gates only).
```

## Docker/build/smoke checks

```text
Not deployed in this PR session. Live path UNVERIFIED until migration + grant + sql-writer/governor rebuild.
```

## Review findings fixed

- Finding: publish failure left orphan workdir
  - Fix: `shutil.rmtree` on publish failure; regression test
  - Evidence: `test_open_removes_workdir_when_publish_fails`
- Finding: channel missing from sql-writer `.env_example`
  - Fix: appended `orion:dig:project`; shape test asserts presence
  - Evidence: `test_subscribed_and_routed`

## Restart required

```bash
# From clean primary main after merge:
# 1) apply migration (auto-apply allowlist / post-pull for orion-sql-writer)
# 2) apply grant:
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-05_grant_orion_readonly_orion_project.sql
# 3) rebuild sql-writer + harness-governor via scripts/safe_docker_build.sh
```

## Risks / follow-ups

- Issues opened: issue #4462 (Swing B tracking; slice 2)
- Issues closed by this PR: issue #4440 (standing-auth recorded in design)
- Live open/list/close UNVERIFIED until deploy
- Max-3 is check-then-act (no DB unique constraint); fine for slice 1
- Slice 2: project_step intention + temporal_self + organs.yaml
- D1: inventory+CI gate next (design locked; no role swap in this PR)
- issue #4402 still needs sudo verify of power-guard `command=`
- D3 leftovers #4441–#4443, #4437–#4439 unchanged

## Status

DONE_WITH_CONCERNS — code+tests green; live mirror UNVERIFIED pending deploy.
