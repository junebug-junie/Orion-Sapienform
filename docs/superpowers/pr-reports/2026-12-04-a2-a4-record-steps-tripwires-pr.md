## Summary

- Completes the Docker door record (safe-sandbox A2): turn steps beside Docker rows, `claimed_turn` from `X-Orion-Turn`, Postgres mirror, loud write faults on `/_door/health`.
- Adds shadow tripwires (A4): minute scan, count-only for 7 days, notify path ready when Juniper enables rules.
- Governor warm and cold paths set per-turn `DOCKER_CONFIG` so Docker CLI sends the turn header.
- Door container runs door + `record_steps` + tripwires + retention under `app.supervise` (redis client added).

## Outcome moved

Acceptance checks 2, 5, 6, and 7 from the sandbox/mesh spec are now implementable and unit-tested. Live proof remains UNVERIFIED until deploy. Check 1 (no socket) already true from PR #4411.

## Current architecture

After PR #4411 the governor has no Docker socket and talks to the door on `orion-door-net`. The door wrote `docker-YYYY-MM-DD.jsonl` only. Rows had no turn id. No step file, no Postgres mirror, no health bus field, no tripwires.

## Architecture touched

- `services/orion-docker-door`: multi-process supervise, bus publish, steps, tripwires, retention.
- `orion/harness`: per-turn `DOCKER_CONFIG` / `X-Orion-Turn`.
- Contracts: `DockerDoorCallV1`, `DoorFaultV1`, channels `orion:record:docker_call` / `orion:record:door_fault`, step channel consumers extended.
- `orion-sql-writer`: `orion_docker_call`, `orion_turn_step` + migration + `orion_readonly` grant.

## Files changed

- `services/orion-docker-door/app/door.py`: claimed_turn, health, fault counter, bus publish hooks.
- `services/orion-docker-door/app/{bus_pub,record_steps,tripwires,retention,supervise}.py`: A2/A4 side processes.
- `orion/harness/turn_docker_config.py` + warm/cold wiring: turn header.
- `orion/schemas/docker_door.py`, registry, channels, organs exempt list.
- `services/orion-sql-db/manual_migration_orion_record_v1.sql` + sql-writer models/routes.
- Tests under door, harness, sql-writer.

## Schema / bus / API changes

- Added: `DockerDoorCallV1`, `DoorFaultV1`; channels `orion:record:docker_call`, `orion:record:door_fault`.
- Added: door HTTP `GET /_door/health`.
- Behavior changed: `orion:harness:run:step` consumers now include door + sql-writer.
- Compatibility notes: host JSONL remains the copy of record; Postgres is query-only.

## Env/config changes

- Added keys (door): `ORION_BUS_URL`, `DOCKER_DOOR_STEP_CHANNEL`, `DOCKER_DOOR_CALL_CHANNEL`, `DOCKER_DOOR_FAULT_CHANNEL`, `DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES`, `DOCKER_DOOR_TRIPWIRE_SHADOW_UNTIL`, `ORION_NOTIFY_URL`, `ORION_NOTIFY_TOKEN`.
- sql-writer `.env_example`: subscribe/route entries for docker_call + harness step.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py`; `--check` ok for this HEAD.
- skipped keys requiring operator action: `ORION_BUS_URL` is never-sync / host placeholder; compose defaults to `redis://bus-core:6379/0` on app-net.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-docker-door/tests/test_door.py \
  services/orion-docker-door/tests/test_door_wall.py -q
# 171 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-docker-door/tests/test_a2_a4.py \
  orion/harness/tests/test_turn_docker_config.py -q
# 10 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-sql-writer/tests/test_orion_record_sql_shape.py -q
# 4 passed

python3 scripts/sync_local_env_from_example.py --check
# ok for this HEAD
```

## Evals run

```text
No eval harness for this seam. Gate tests cover claimed_turn, health/faults, steps, tripwire shadow, DOCKER_CONFIG, migration/route shape.
```

## Docker/build/smoke checks

```text
Not built or deployed (Juniper gate). After merge: door first (creates orion-door-net), then governor, then sql-writer; apply manual_migration_orion_record_v1.sql via post-pull path.
```

## Review findings fixed

- Finding: Sonnet subagents could not run (quota). Review was done in-session against the spec acceptance checks.
  - Fix: shipped tests for claims 2/5/6/7 shape; live path left UNVERIFIED.
  - Evidence: pytest commands above.

## Restart required

```bash
# From clean primary main checkout synced with origin/main, after merge:
scripts/safe_docker_build.sh orion-docker-door up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-sql-writer up -d --build
# Confirm migration applied for orion_docker_call / orion_turn_step.
# Live checks: dig record --steps; GET door /_door/health; one refused restart with claimed_turn.
```

## Risks / concerns

- Severity: medium
- Concern: `ORION_BUS_URL` must reach app-net Redis or health shows `bus=down` and tripwire dead-man fires after shadow ends.
- Mitigation: compose default `redis://bus-core:6379/0`; dual-home already on door; health exposes `bus`.

- Severity: low
- Concern: first 7 days produce counts only — no Juniper notice until `DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES` is set after shadow.
- Mitigation: intentional per Juniper 2026-12-03; daily count file under the record folder.

- Severity: medium
- Concern: `claimed_turn` is a claim (Orion is root in the governor).
- Mitigation: unknown-turn tripwire in the same patch; no header is counted, not notified by default.

## Issues

- Opened: none
- Closed: none (projects / D1 / D3 stay deferred)

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4423
