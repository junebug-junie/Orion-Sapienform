## Summary

- `scripts/safe_docker_build.sh` unsets every key named in the service `.env` before `docker compose`, so shell exports cannot override `--env-file` during `${VAR}` interpolation.
- Live jam (2026-12-06): Hub’s `POSTGRES_URI=127.0.0.1:55432` in the deploy shell made durable-runs crash-loop after a clean rebuild; service `.env` correctly said `orion-athena-sql-db:5432`.
- Escape hatch: `ORION_ALLOW_SHELL_COMPOSE_ENV=1`.
- Regression test + docker-deploy contract note.

## Outcome moved

Deploy footgun: app-net services no longer inherit Hub localhost DB URLs from the calling shell.

## Current architecture

Compose YAML uses `${POSTGRES_URI}` etc. Docker Compose prefers the process environment over `--env-file` for that interpolation. The wrapper already passed dual `--env-file` flags but did not clear conflicting shell keys.

## Architecture touched

- `scripts/safe_docker_build.sh`
- `docs/agent-contract/docker-deploy.md`
- tests under `tests/scripts/`

## Files changed

- `scripts/safe_docker_build.sh`: unset service `.env` keys before compose
- `tests/scripts/test_safe_docker_build_env_file_wins.py`: regression + allow override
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
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/scripts/test_safe_docker_build_env_file_wins.py \
  tests/scripts/test_safe_docker_build_compose_file.py \
  tests/scripts/test_safe_docker_build_heartbeat.py -q
→ 9 passed
```

## Evals run

```text
No eval harness for this deploy wrapper seam.
```

## Docker/build/smoke checks

```text
Script-only; no service image rebuild required for the guard itself.
```

## Review findings fixed

- Finding: none yet (thin wrapper + test)
  - Fix:
  - Evidence:

## Restart required

```text
No restart required. The next `scripts/safe_docker_build.sh … up` uses the guard.
```

## Risks

- A rare intentional shell override of a service `.env` key needs `ORION_ALLOW_SHELL_COMPOSE_ENV=1`.
- Issues opened: none
- Issues closed: none

## Status

DONE
