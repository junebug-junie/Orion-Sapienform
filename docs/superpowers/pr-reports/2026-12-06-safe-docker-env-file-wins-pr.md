## Summary

- `scripts/safe_docker_build.sh` unsets every key named in the root `.env` or the service `.env` before `docker compose`, so shell exports cannot override `--env-file` during `${VAR}` interpolation.
- Live jam (2026-12-06): Hub’s `POSTGRES_URI=127.0.0.1:55432` in the deploy shell made durable-runs crash-loop after a clean rebuild; service `.env` correctly said `orion-athena-sql-db:5432`.
- Guard covers both env files, named-but-empty keys, `export`/`indented` forms, a process/compose denylist, and stderr drop/bypass logs.
- Escape hatch: `ORION_ALLOW_SHELL_COMPOSE_ENV=1`.
- Hub host-DSN rename deferred to a follow-up issue.

## Outcome moved

Deploy footgun: app-net services no longer inherit Hub localhost DB URLs from the calling shell.

## Current architecture

Compose YAML uses `${POSTGRES_URI}` etc. Docker Compose prefers the process environment over `--env-file` for that interpolation. The wrapper already passed dual `--env-file` flags but did not clear conflicting shell keys.

## Architecture touched

- `scripts/safe_docker_build.sh`
- `docs/agent-contract/docker-deploy.md`
- tests under `tests/scripts/`

## Files changed

- `scripts/safe_docker_build.sh`: unset root + service `.env` keys before compose; denylist; drop logging
- `tests/scripts/test_safe_docker_build_env_file_wins.py`: root-only key, empty key, export/indent, no service `.env`, denylist, allow override
- `docs/agent-contract/docker-deploy.md`: document the rule
- `docs/superpowers/pr-reports/2026-12-06-safe-docker-env-file-wins-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: deploy wrapper env interpolation source of truth
- Compatibility notes: intentional shell overrides need `ORION_ALLOW_SHELL_COMPOSE_ENV=1`

## Env/config changes

- Added keys: none (runtime override `ORION_ALLOW_SHELL_COMPOSE_ENV` only)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/scripts/test_safe_docker_build_env_file_wins.py \
  tests/scripts/test_safe_docker_build_compose_file.py \
  tests/scripts/test_safe_docker_build_heartbeat.py -q
→ 14 passed
```

## Evals run

```text
No eval harness for this deploy wrapper seam.
```

## Docker/build/smoke checks

```text
Script-only; no service image rebuild required for the guard itself.
Pre-PR live proof: `env -u POSTGRES_URI` redeploy stopped the durable-runs crash loop.
Post-merge container DSN check: UNVERIFIED until the next safe_docker_build up.
```

## Review findings fixed

- Finding: guard read only service `.env`, not root
  - Fix: loop both `.env` and `services/$SERVICE/.env`
  - Evidence: `test_root_env_key_also_clears_shell`, `test_no_service_env_still_clears_root_named_keys`
- Finding: no denylist for PATH/COMPOSE_*/DOCKER_*
  - Fix: `_orion_shell_compose_denylist`
  - Evidence: `test_denylist_keeps_path_and_compose_project_name`
- Finding: silent drop / silent bypass
  - Fix: stderr lines for dropped keys and `ORION_ALLOW_SHELL_COMPOSE_ENV=1`
  - Evidence: assertions on `proc.stderr` in env-file-wins tests
- Finding: missing cases (empty key, export/indent, no service `.env`)
  - Fix: expanded tests
  - Evidence: 14 passed
- Finding: Hub live `.env` still holds host `POSTGRES_URI`
  - Fix: deferred — issue filed (rename to `HUB_POSTGRES_URI`)
  - Evidence: see Risks

## Restart required

```text
No restart required. The next `scripts/safe_docker_build.sh … up` uses the guard.
```

## Risks

- A rare intentional shell override of a service `.env` key needs `ORION_ALLOW_SHELL_COMPOSE_ENV=1`.
- Hub host DSN still shares the `POSTGRES_URI` name; deploy guard mitigates, rename is follow-up.
- Issues opened: issue #4492 (rename Hub host DSN to `HUB_POSTGRES_URI`)
- Issues closed: none

## Status

DONE
