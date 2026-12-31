# PR report: Hermes body-runtime Docker serial (host_reach)

## Summary

- Juniper decided Hermes `host_reach` for `/dev/ttyUSB0` (issue #4485); registry entry is `decided`.
- Compose mounts `devices:` and runs `app.cli listen --seconds 3600` (Dockerfile stays idle).
- Wiring doc + README + body-runtime CI updated for the new contract.
- athena/circe excludes unchanged; no deploy in this PR.

## Outcome moved

Docker on Hermes can legally mount the CH340 and listen for real, once this lands on `main` and is brought up only on Hermes.

## Current architecture

Compose was idle with no `devices:` because host_reach for `/dev/ttyUSB0` was undecided. Live path was Hermes host CLI only.

## Architecture touched

- `config/integration/host_reach.yaml` — new decided reason `devices:/dev/ttyUSB0`
- `services/orion-body-runtime/docker-compose.yml` — devices + listen command
- Docs / CI assertions flipped from “must be idle” to “must have devices + listen”

## Files changed

- `config/integration/host_reach.yaml`: decided Hermes body serial entry (ref #4485)
- `services/orion-body-runtime/docker-compose.yml`: `devices:` + `app.cli listen`
- `services/orion-body-runtime/README.md`: Docker path documented
- `docs/hardware/orion-body-wiring.md`: decision + open-item update
- `.github/workflows/orion-body-runtime-tests.yml`: compose/host_reach assertions
- `docs/pr-reports/2026-12-06-body-runtime-hermes-docker.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none on the bus; compose runtime command only
- Compatibility notes: host CLI `nudge` unchanged; still requires `--i-am-present`

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no (still `ORION_BODY_SERIAL_PORT=/dev/ttyUSB0`)
- local `.env` synced: N/A (no `.env_example` change)
- skipped keys requiring operator action: none

## Tests run

```text
python3 scripts/check_host_reach.py
  -> ok (new decided entry printed for review, ref #4485)

PYTHONPATH=. pytest services/orion-body-runtime/tests -q
  -> 7 passed

pytest tests/scripts/test_rebuild_affected_services.py::test_athena_pull_never_rebuilds_body_runtime \
       tests/scripts/test_rebuild_affected_services.py::test_circe_pull_never_rebuilds_body_runtime -q
  -> 2 passed

docker compose -f services/orion-body-runtime/docker-compose.yml config
  -> devices /dev/ttyUSB0 + app.cli listen present
```

## Evals run

```text
No body-runtime eval harness for Docker serial; host_reach gate + compose config CI cover the contract.
```

## Docker/build/smoke checks

```text
compose config only (CI shape). Live Hermes `safe_docker_build.sh` / `up` NOT run in this PR —
deploy only after merge, from clean primary main on Hermes.
```

## Review findings fixed

- Finding: Dockerfile comment still claimed compose stayed idle
  - Fix: comment now says compose overrides to listen; CMD remains idle
  - Evidence: `services/orion-body-runtime/Dockerfile`
- Finding: host_reach entry sort / brittle CI grep / undocumented 3600 restart
  - Fix: entry before mesh-guardian; CI asserts via YAML parse; compose notes hourly exit+restart
  - Evidence: host_reach.yaml, workflow, docker-compose.yml (review agent APPROVE nits)

## Restart required

```text
After merge, on Hermes only (not athena/circe):

  # from clean primary main synced with origin/main:
  scripts/safe_docker_build.sh orion-body-runtime up -d --build

Then confirm container logs show telemetry lines (mode=…). Host CLI still used for attended nudge.
```

## Risks / concerns

- Severity: medium (host device in container)
- Concern: live container listen on Hermes is UNVERIFIED until post-merge deploy; CH340 path must exist or compose refuses to start
- Mitigation: Hermes-only deploy; athena/circe excluded; attended-only nudge; E_STOP still open (#4449)
- Issues: closes #4485 (decision); opened #4497 (listener liveness), #4498 (refuse up off Hermes); does not close #4449 / #4448
- Orion round-1: exclusive serial lock + literal devices path; answered on thread f7b465016fbe

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4488
