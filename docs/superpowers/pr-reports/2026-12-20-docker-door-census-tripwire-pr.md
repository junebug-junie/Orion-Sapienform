## Why this exists

Hub's Pending Attention panel was receiving daily false warnings (`docker_door_no_header_while_turn`) claiming Docker calls lacked a turn id during active turns. Checking the live record (`/mnt/storage-warm/orion-record/docker-2026-12-19.jsonl` and `docker-2026-12-20.jsonl`) showed every single row without a turn id was an internal `CENSUS` audit row written by the door's own hourly container check (`write_census_socket_audit` in `services/orion-docker-door/app/census.py`), not a call from Orion's shell.

## The broader arc

This belongs to the Safe Sandbox and Mesh Least Privilege design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`), which puts a filtering proxy (`orion-docker-door`) in front of the Docker socket, records every call and turn step, runs hourly `host_reach` container audits (D3), and surfaces real anomalies to Juniper as Pending Attention cards (A4).

## What came before

- PR #4423 added the A2/A4 turn-step record and tripwire rules (`no_header_while_turn`, `unknown_turn`, and `late_no_turn_id`).
- PR #4432 added the D3 hourly `host_reach` census and `write_census_socket_audit()`, which writes one `method="CENSUS"`, `caller_ip="census"`, `claimed_turn=""` summary row per hour into `docker-YYYY-MM-DD.jsonl`.
- PR #5175 enabled Pending Attention cards for every Docker door tripwire rule, which made the hourly `CENSUS` rows visible as daily `docker_door_no_header_while_turn` warnings whenever a census run overlapped an active Orion turn.

## Related tickets

No existing GitHub issue tracked this false alarm (checked open issues for `no_header_while_turn` and `CENSUS`).

## What this changes

Juniper will no longer get false `docker_door_no_header_while_turn` Pending Attention cards when the hourly `host_reach` census runs during an active Orion turn, and restart catch-up scans will no longer count internal `CENSUS` rows as `late_no_turn_id`. Real network calls missing `X-Orion-Turn` — including any caller attempting to send `method="CENSUS"` — still trigger `no_header_while_turn` and `late_no_turn_id`.

## What this does not do

- Does not change `write_census_socket_audit()` or remove `CENSUS` audit rows from `docker-YYYY-MM-DD.jsonl` or `orion:record:docker_call`.
- Does not change `services/orion-docker-door/app/report.py` summary grouping for `CENSUS` rows.
- Not yet deployed or verified on the live `orion-docker-door` container; verified by unit tests and read-only replay against `/mnt/storage-warm/orion-record/docker-2026-12-19.jsonl` and `docker-2026-12-20.jsonl`.

## Summary

- Added `_is_census_audit_row(row)` in `services/orion-docker-door/app/tripwires.py`, matching both `caller_ip == "census"` and `method == "CENSUS"` (network callers get `caller_ip` from the TCP peer IP in `door.py` and cannot forge `"census"`).
- Excluded `_is_census_audit_row(row)` from `no_header_while_turn` in `classify_docker_row()` and from `late_no_turn_id` in `scan()`.
- Added regression test `test_census_audit_row_does_not_trigger_no_header_while_turn` in `services/orion-docker-door/tests/test_a2_a4.py` covering the real `write_census_socket_audit()` producer, spoofed network `method="CENSUS"` rows, and late-scan behavior.

## Outcome moved

Eliminates false-positive `docker_door_no_header_while_turn` Pending Attention cards (18 false hits in the 2026-12-19 01:40 UTC to 2026-12-20 00:30 UTC window reduced to 0 on live record replay).

## Current architecture

`services/orion-docker-door/app/census.py` appends one summary row per hourly run to `docker-YYYY-MM-DD.jsonl` with `method="CENSUS"`, `caller_ip="census"`, and `claimed_turn=""`. `services/orion-docker-door/app/tripwires.py` scans every row in `docker-YYYY-MM-DD.jsonl` and fires `no_header_while_turn` whenever `claimed_turn` is empty and a turn was active in the last 120 seconds (or `late_no_turn_id` when scanned late).

## Architecture touched

- `services/orion-docker-door/app/tripwires.py` (`_is_census_audit_row`, `classify_docker_row`, `scan`)
- `services/orion-docker-door/tests/test_a2_a4.py`

## Files changed

- `services/orion-docker-door/app/tripwires.py`: skip internal `CENSUS` audit rows (`caller_ip == "census"` and `method == "CENSUS"`) in `no_header_while_turn` and `late_no_turn_id`.
- `services/orion-docker-door/tests/test_a2_a4.py`: add regression test covering `write_census_socket_audit()`, spoofed network `method="CENSUS"` rows, and late scans.
- `docs/superpowers/pr-reports/2026-12-20-docker-door-census-tripwire-pr.md`: PR report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: internal `CENSUS` audit rows in `docker-YYYY-MM-DD.jsonl` no longer fire `no_header_while_turn` or increment `late_no_turn_id`.
- Compatibility notes: backward-compatible with existing `docker-*.jsonl` records.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exited 0 (0 keys changed)
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-docker-door/tests -q
208 passed, 1 warning in 2.69s

git diff --check -> exit 0
python3 scripts/sync_local_env_from_example.py --check -> exit 0
python3 scripts/check_env_template_parity.py -> PASS (91 service(s) compared)

Live record replay (read-only):
docker-2026-12-19.jsonl -> 0 no_header_while_turn hits (was 18+ during active turns)
docker-2026-12-20.jsonl -> 0 no_header_while_turn hits
```

## Evals run

```text
services/orion-docker-door has no evals/ directory; verified via unit tests and read-only replay over the live 2026-12-19 and 2026-12-20 docker record files.
```

## Docker/build/smoke checks

```text
Pure Python logic change inside services/orion-docker-door/app/tripwires.py; no Dockerfile or dependency changes. Not deployed to the live container (requires Juniper's deploy approval after merge).
```

## Review findings fixed

- Finding: (nit) Late-scan test did not assert that a spoofed network `method="CENSUS"` row read late still records `late_no_turn_id`.
  - Fix: Appended the spoofed row in `test_census_audit_row_does_not_trigger_no_header_while_turn` and asserted `scan(..., now=later)` returns `["late_no_turn_id"]`.
  - Evidence: `services/orion-docker-door/tests/test_a2_a4.py` passes (208 passed).
- Finding: (nit) `services/orion-docker-door/app/report.py` still counts hourly `CENSUS` rows in `Calls through the door` and splits `Passed, by kind` per `run_id`.
  - Fix: Left out of scope for this alarm fix (not a live alert).
  - Evidence: Noted under "What this does not do".

## Restart required

```bash
scripts/safe_docker_build.sh orion-docker-door up -d --build
```

## Risks / concerns

- Severity: Low
- Concern: If a future internal writer emits `caller_ip="census"` with a non-census method, it will still be checked because `_is_census_audit_row` requires both `caller_ip == "census"` and `method == "CENSUS"`.
- Mitigation: Verified `door.py` always sets `caller_ip` from TCP `peername`, so network callers cannot forge `caller_ip="census"`.

## PR link

Pending PR creation.
